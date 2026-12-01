"""Audit the archived left and right wrist surfaces before and after WiLoR."""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from egosmplx_pipeline.io import read, sha, write

RUN=Path(__file__).resolve().parent
OUT=RUN.parents[1]/'outputs/v004_07_wrist_width'
sys.path.insert(0,str(RUN.parent/'2026-12-01_video004_shoulder_hinge'))
from fit_arms import ArmMesh, elbow_model, full_counts, gate, matrix_angle, prior, proj, src

KEY='v004_07'
SIDES=('left','right')
ZERO=torch.zeros((6,3),dtype=torch.float64)
OFFSETS=(-10,0,10,20,30)


def unit(v):
    return v/np.linalg.norm(v)


def intersect_plane(triangles,wrist,axis,offset):
    origin=wrist+offset*axis/1000
    distances=(triangles-origin)@axis
    pieces=[]
    for a,b in ((0,1),(1,2),(2,0)):
        take=(distances[:,a]<0)!=(distances[:,b]<0)
        sample=triangles[take]
        weight=(distances[take,a]/(distances[take,a]-distances[take,b]))[:,None]
        points=sample[:,a]+weight*(sample[:,b]-sample[:,a])
        pieces.append(points[np.linalg.norm(points-origin,axis=1)<.055])
    return origin,np.unique(np.concatenate(pieces),axis=0)


def projected(camera,transform,points):
    return camera.world2camera(points@transform[:3,:3].T+transform[:3,3])


def wrist_steps(mesh,faces,views,cameras,neutral_pixels):
    v,j=mesh
    result={}
    for i,side in enumerate(SIDES):
        wrist=j[20+i]
        axis=unit(j[18+i]-wrist)
        triangles=v[faces]
        sections=[]
        for offset in OFFSETS:
            origin,points=intersect_plane(triangles,wrist,axis,offset)
            if len(points)<3:
                raise RuntimeError(f'Missing wrist section {side} at {offset} mm')
            normal=unit(np.cross(axis,np.eye(3)[np.argmin(abs(axis))]))
            tangent=np.cross(axis,normal)
            plane=(points-origin)@np.stack([normal,tangent]).T
            hull=cv2.convexHull((1000*plane).astype(np.float32))
            angles=np.deg2rad(np.arange(180))
            directions=np.column_stack([np.cos(angles),np.sin(angles)])
            widths=np.ptp(plane@directions.T,axis=0)*1000
            pixels=[]
            for k,(cam,t) in enumerate(zip(cameras,views)):
                along=unit(neutral_pixels[k,i,1]-neutral_pixels[k,i,0])
                across=np.array([-along[1],along[0]])
                uv=projected(cam,t,points)
                pixels.append(float(np.ptp(uv@across)))
            sections.append(dict(offset_mm=offset,patch_vertices=len(points),width_mm=[float(widths.min()),float(widths.max())],
                                 hull_area_mm2=cv2.contourArea(hull),width_px=pixels))
        result[side]=sections
    return result


def draw_panel(preview,close,markers,title,center):
    h,w=preview.shape[:2]
    x=int(np.clip(center[0]-135,0,w-270))
    y=int(np.clip(center[1]-70,0,h-185))
    image=close.copy()
    for point,color,kind in markers:
        coord=tuple(np.rint(point).astype(int))
        cv2.drawMarker(image,coord,(10,10,10),kind,13,3,cv2.LINE_AA)
        cv2.drawMarker(image,coord,color,kind,13,1,cv2.LINE_AA)
    image=image[y:y+185,x:x+270]
    image=cv2.copyMakeBorder(image,28,0,0,0,cv2.BORDER_CONSTANT,value=(31,27,25))
    cv2.putText(image,title,(8,19),cv2.FONT_HERSHEY_SIMPLEX,.47,(245,245,245),1,cv2.LINE_AA)
    return image


def forearm_check(layer,pose,pack,parents,rest,after,faces,parts,views,cameras,neutral_pixels):
    world=prior.fk(pose,pack,rest,parents)[1]
    mesh=ArmMesh(layer,pose,pack,{0:world[20]})
    initial=mesh.model(ZERO,ZERO[:,0])
    assert np.max(np.abs(initial[0].numpy()-after[0]))<3e-6
    forearm=elbow_model.Elbow(rest,0)
    flexion_side=forearm.decompose(initial[2][18].numpy())[:2]
    records=[]
    best=None
    baseline_counts=full_counts(after[0],faces,parts)
    checked=[]
    for angle in range(-165,166,15):
        roll=ZERO[:,0].clone()
        roll[4]=np.deg2rad(angle)
        v,j,local,world_rot=mesh.model(ZERO,roll)
        wrist=float(torch.rad2deg(matrix_angle(local[20])))
        euler=forearm.decompose(local[18].numpy())
        np.testing.assert_allclose(euler[:2],flexion_side,atol=1e-8)
        # The observed elbow bend is held fixed. This diagnostic bounds only the
        # forearm twist that it changes.
        iterations=dict(forearm_increment_deg=angle,wrist_deg=wrist,elbow_flexion_side_twist_deg=euler.tolist(),
                        allowed=bool(elbow_model.LOW[2]<=euler[2]<=elbow_model.HIGH[2]))
        records.append(iterations)
        assert float((j-initial[1]).abs().max())<1e-6
        assert float((world_rot[20]-initial[3][20]).abs().max())<1e-6
        if iterations['allowed'] and wrist<=100:
            vertices=v.numpy()
            counts=full_counts(vertices,faces,parts)
            metrics=wrist_steps((vertices,j.numpy()),faces,views,cameras,neutral_pixels)
            iterations['intersections']=counts
            iterations['left_section_10mm']=metrics['left'][2]
            if all(counts[k]<=v for k,v in baseline_counts.items()):
                checked.append((iterations,(vertices,j.numpy())))
        if iterations['allowed'] and (best is None or wrist<best[0]):
            best=(wrist,iterations,(v.numpy(),j.numpy()))
    if best is None:
        return dict(sweep=records,selected=None),{}
    _,selected,state=best
    sections=wrist_steps(state,faces,views,cameras,neutral_pixels)
    evidence=dict(sweep=records,selected=selected,sections=sections,original_intersections=baseline_counts,
                  no_added_intersections=None)
    variants={'Forearm rotation test':state}
    if checked:
        trial,trial_state=max(checked,key=lambda pair:min(pair[0]['left_section_10mm']['width_px']))
        evidence['no_added_intersections']=trial
        if trial is not selected:
            variants['Lower collision trial']=trial_state
    return evidence,variants


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    cases,_=gate.inputs()
    case=cases[KEY]
    body,pack=case['body'],case['pack']
    views=case['views']
    model,Camera=src.v3.ref.common.setup_model()
    layer=model.layer['neutral'].eval()
    faces=np.asarray(model.face,np.int32)
    rest=(layer.J_regressor@layer.v_template).detach().numpy().astype(float)
    parents=layer.parents.numpy()
    world=prior.fk(body,pack,rest,parents)[1]
    samples=read(gate.RUN/'evidence/hands.json')['samples'][KEY]
    src.OUT=gate.OUT
    means=layer.pose_mean.numpy().reshape(-1,3)[25:]
    hand_template=np.zeros((53,3),np.float32)
    hand_template[23:]=-means
    _,hand_rest=src.mesh(layer,hand_template,dict(betas=np.zeros(10),global0=np.zeros(3)))
    pose,_=src.attach(body,layer,means,hand_rest,views,gate.receipts_for_attachment(KEY,samples),KEY,world)
    first=src.mesh(layer,body,pack)
    after=src.mesh(layer,pose,pack)
    ref=read(gate.RUN/'evidence/results.json')['cases'][KEY]['obj']
    path=gate.OUT/'export'/ref['name']
    loaded,ft=src.load_obj(path)
    assert sha(path)==ref['sha256'] and np.array_equal(ft,faces) and np.max(abs(loaded-after[0]))<1e-8
    assert np.array_equal(first[1][:22],after[1][:22])
    config=list(map(read,gate.cameras()))
    cameras=[Camera(p) for p in gate.cameras()]
    neutral_pixels=np.array([[projected(cam,t,first[1][[20+i,18+i]]) for i in range(2)] for cam,t in zip(cameras,views)])
    detected={r['native_index']:r for r in case['row']['points']}
    per_eye={}
    photos=[]
    for k,eye in enumerate(SIDES):
        path=gate.OUT/'images'/f'{KEY}_{eye}.png'
        assert sha(path)==read(gate.RUN/'evidence/inputs.json')['cases'][KEY]['images'][k]
        image=cv2.imread(str(path))
        photos.append(image)
        h,w=image.shape[:2]
        per_eye[f'cam{3+k}']={}
        for i,side in enumerate(SIDES):
            wrist=neutral_pixels[k,i,0]
            pixel=np.asarray(detected[20+i]['xy'][k])
            per_eye[f'cam{3+k}'][side]=dict(projected=wrist.tolist(),detected=pixel.tolist(),
                residual_px=float(np.linalg.norm(wrist-pixel)),projected_border_px=float(min(*wrist,w-1-wrist[0],h-1-wrist[1])))
    states={'D v3 body':first,'D v3 + WiLoR':after}
    sections={name:wrist_steps(mesh,faces,views,cameras,neutral_pixels) for name,mesh in states.items()}
    colors=np.zeros(len(faces),np.uint8)
    parts=proj.groups(layer,faces)
    intervention,alternatives=forearm_check(layer,pose,pack,parents,rest,after,faces,parts,views,cameras,neutral_pixels)
    states.update(alternatives)
    for i,p in enumerate(('head','L_hand','R_hand'),1):
        colors[parts==p]=i
    images=[]
    for side_index,side in enumerate(SIDES):
        for k,(photo,cam,t) in enumerate(zip(photos,config,views)):
            row=[]
            center=neutral_pixels[k,side_index,0]
            obs=detected[20+side_index]['xy'][k]
            markers=[(obs,(0,223,255),cv2.MARKER_TILTED_CROSS),(center,(255,230,25),cv2.MARKER_CROSS)]
            rays=proj.units_by_eye(t,cam,photo.shape[1::-1])
            row.append(draw_panel(photo,photo,markers,f'cam{3+k} {side} | photo',center))
            for name,(mesh,_) in states.items():
                overlay,_=proj.mesh_overlay(proj.make_scene(mesh,faces),len(faces),colors,photo,rays)
                row.append(draw_panel(photo,overlay,markers,name,center))
            images.append(np.hstack(row))
    chart=RUN/'assets'/'wrist_comparison.jpg'
    assert cv2.imwrite(str(chart),np.vstack(images),[cv2.IMWRITE_JPEG_QUALITY,94])
    angles={name:np.rad2deg(np.linalg.norm(p[19:21],axis=1)).tolist() for name,p in [('D v3 body',body),('D v3 + WiLoR',pose)]}
    write(RUN/'evidence'/'results.json',dict(key=KEY,mesh_verified_against_archive=ref['sha256'],
          per_eye=per_eye,hand_sources={s:samples[s]['status'] for s in SIDES},
          local_wrist_angle_deg=angles,checks=sections,intervention=intervention,
          max_wrist_center_change_mm=float(np.max(np.linalg.norm(first[1][20:22]-after[1][20:22],axis=1))*1000),
          asset=dict(path=chart.name,sha256=sha(chart)),exit_status=0))


if __name__=='__main__':
    main()
