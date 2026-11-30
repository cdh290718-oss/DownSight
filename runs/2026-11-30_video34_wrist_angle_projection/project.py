"""Ray-cast the frozen wrist-gated OBJ and compare its 12 joints to the prior fit."""
from hashlib import sha256
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import open3d as o3d
import torch

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[1]
OUT=ROOT/'outputs/video34_wrist_angle_projection_20261130'
GATED=RUN.parent/'2026-11-29_video34_dv3_wrist_gated'
ANGLE=RUN.parent/'2026-11-30_video34_wilor_wrist_angle_gate'
MESHES=ROOT/'outputs/video34_wilor_wrist_angle_gate_20261130/export'
sys.path.insert(0,str(GATED))
import render_results as gate
sys.path.insert(0,str(RUN.parent/'2026-11-23_floor24_intersections'))
from inspect_obj import groups
from calibrate import rays

src=gate.src
read,sha,write=gate.read,gate.sha,gate.write
CATEGORIES=('Body','Head','Left hand','Right hand')
COLORS=np.array([[243,163,77],[219,111,230],[25,169,255],[143,229,41]],np.uint8)
AUTO=(245,228,50)
BEFORE=(35,158,250)
AFTER=(67,239,119)
DARK=(25,27,31)


def label(img,s,origin,scale=.65,color=(239,241,245)):
    cv2.putText(img,s,origin,cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)


def header(img,left,legend):
    board=cv2.copyMakeBorder(img,56,0,0,0,cv2.BORDER_CONSTANT,value=DARK)
    label(board,left,(15,34),.72)
    x=510
    for name,clr in legend:
        color=tuple(int(c) for c in clr)
        cv2.rectangle(board,(x,22),(x+19,36),color,cv2.FILLED)
        label(board,name,(x+27,35),.64)
        x+=33+cv2.getTextSize(name,cv2.FONT_HERSHEY_SIMPLEX,.64,1)[0][0]+20
    return board


def units_by_eye(transform,cam,size):
    width,height=size
    y,x=np.indices((height,width))
    uv=np.column_stack((x.ravel(),y.ravel()))
    R,t=transform[:3,:3],transform[:3,3]
    d=rays(uv,cam)@R
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    return np.column_stack([np.broadcast_to(-R.T@t,d.shape),d]).astype('float32')


def make_scene(vertices,faces):
    scene=o3d.t.geometry.RaycastingScene(nthreads=1)
    scene.add_triangles(o3d.core.Tensor(vertices.astype('float32')),
                        o3d.core.Tensor(faces.astype('uint32')))
    return scene


def mesh_overlay(scene,count,labels,photo,ray):
    hits=scene.cast_rays(o3d.core.Tensor(ray),nthreads=1)
    ids=hits['primitive_ids'].numpy()
    valid=ids<count
    idx=labels[ids[valid]]
    normal=hits['primitive_normals'].numpy()[valid]
    assert valid.any() and np.isfinite(normal).all()
    lighting=.71+.29*np.abs(np.sum(normal*ray[valid,3:],axis=1)).clip(0.,1.)
    region=photo.reshape(-1,3)[valid]
    output=photo.copy()
    output.reshape(-1,3)[valid]=np.rint(.33*region+.67*COLORS[idx]*lighting[:,None]).astype(np.uint8)
    pixels=np.bincount(idx,minlength=len(CATEGORIES))
    assert pixels.sum()==valid.sum()
    return output,{k:int(v) for k,v in zip(CATEGORIES,pixels)}


def joint_markers(photo,rows,model_color):
    img=photo.copy()
    def pixel(p):
        return tuple(np.rint(p).astype(int))
    for r in rows:
        if not r['valid']:
            continue
        a,b=pixel(r['detection']),pixel(r['projection'])
        cv2.line(img,a,b,(25,25,28),4,cv2.LINE_AA)
        cv2.line(img,a,b,(220,223,226),1,cv2.LINE_AA)
    for r in rows:
        if not r['valid']:
            continue
        a,b=pixel(r['detection']),pixel(r['projection'])
        cv2.drawMarker(img,a,(10,12,14),cv2.MARKER_TILTED_CROSS,15,4,cv2.LINE_AA)
        cv2.drawMarker(img,a,AUTO,cv2.MARKER_TILTED_CROSS,15,2,cv2.LINE_AA)
        cv2.circle(img,b,8,(10,12,14),4,cv2.LINE_AA)
        cv2.circle(img,b,8,model_color,2,cv2.LINE_AA)
    return img


def save(name,image):
    path=RUN/'assets'/f'{name}.jpg'
    assert cv2.imwrite(str(path),image,[cv2.IMWRITE_JPEG_QUALITY,94])
    assert cv2.imread(str(path)).shape==image.shape
    return dict(name=path.name,sha256=sha(path),size=image.shape[1::-1])


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    inputs=read(GATED/'evidence/inputs.json')
    prev=read(GATED/'evidence/results.json')['cases']
    after=read(ANGLE/'evidence/results.json')['cases']
    assert len(prev)==len(after)==20 and set(prev)==set(after)
    model,_=src.v3.ref.common.setup_model()
    layer=model.layer['neutral'].eval()
    faces=np.asarray(model.face,np.int32)
    parts=groups(layer,faces)
    labels=np.zeros(len(faces),np.uint8)
    for i,tag in enumerate(('head','L_hand','R_hand'),1):
        labels[parts==tag]=i
    assert set(labels)=={0,1,2,3}
    cams=list(map(read,gate.cameras()))
    assert [sha(p) for p in gate.cameras()]==inputs['cameras']
    poses,fits=gate.inputs()
    assert fits==read(ANGLE/'evidence/results.json')['body_fits']
    grids={}
    results={}
    overviews={'003':[],'004':[]}
    for key in after:
        obj=after[key]['obj']
        path=MESHES/obj['name']
        assert sha(path)==obj['sha256']
        vertices,topology=src.load_obj(path)
        assert np.array_equal(topology,faces)
        previous_obj=prev[key]['obj']
        prev_path=gate.OUT/'export'/previous_obj['name']
        assert sha(prev_path)==previous_obj['sha256']
        before_mesh,before_topology=src.load_obj(prev_path)
        assert np.array_equal(before_topology,faces)
        scene=make_scene(vertices,faces)
        change=not np.array_equal(before_mesh,vertices)
        scene0=make_scene(before_mesh,faces) if change else scene
        meshes={'before':[],'after':[]}
        point_rows={'before':[],'after':[]}
        details={}
        for i,(eye,t,cam) in enumerate(zip(gate.SIDES,poses[key]['views'],cams)):
            eye_label=f'cam{i+3}'
            photo_path=gate.OUT/'images'/f'{key}_{eye}.png'
            assert sha(photo_path)==inputs['cases'][key]['images'][i]
            photo=cv2.imread(str(photo_path))
            assert photo.shape==(720,1280,3)
            cache=(eye,t.tobytes())
            if cache not in grids:
                grids[cache]=units_by_eye(t,cam,photo.shape[1::-1])
            overlay,pixels=mesh_overlay(scene,len(faces),labels,photo,grids[cache])
            previous,previous_pixels=mesh_overlay(scene0,len(faces),labels,photo,grids[cache]) if change else (overlay,pixels)
            meshes['before'].append(header(previous,key+'  '+eye_label+'   MESH BEFORE',zip(CATEGORIES,COLORS)))
            meshes['after'].append(header(overlay,key+'  '+eye_label+'   MESH AFTER',zip(CATEGORIES,COLORS)))
            pre=prev[key]['views'][eye_label]['points']
            post=after[key]['views'][eye_label]['points']
            assert len(pre)==len(post)==12
            assert all((a['joint'],a['valid'],a['detection'])==(b['joint'],b['valid'],b['detection'])
                       for a,b in zip(pre,post))
            p0,p1=[np.array([r['projection'] for r in rows]) for rows in (pre,post)]
            shifts=np.linalg.norm(p1-p0,axis=1)
            assert shifts.max()<1e-6
            for token,rows,color,caption in (
                    ('before',pre,BEFORE,'BEFORE WRIST GATE'),
                    ('after',post,AFTER,'AFTER WRIST GATE')):
                point_rows[token].append(header(joint_markers(photo,rows,color),
                    key+'  '+eye_label+'   '+caption,[('RW20000 detection',AUTO),('SMPL-X projection',color)]))
            details[eye_label]=dict(photo_sha256=sha(photo_path),visible_mesh_pixels=pixels,
                visible_mesh_pixels_before=previous_pixels,
                joints=[dict(name=r['joint'],valid=r['valid'],detected_px=r['detection'],
                         before_px=q['projection'],after_px=r['projection'],shift_px=float(s))
                        for q,r,s in zip(pre,post,shifts)],
                max_shift_px=float(shifts.max()),before_rmse_px=prev[key]['views'][eye_label]['rmse_px'],
                after_rmse_px=after[key]['views'][eye_label]['rmse_px'])
        mesh_sheet=np.vstack([np.hstack(meshes[k]) for k in ('before','after')])
        joint_sheet=np.vstack([np.hstack(point_rows[k]) for k in ('before','after')])
        results[key]=dict(source_obj_sha256=obj['sha256'],before_obj_sha256=previous_obj['sha256'],mesh_changed=change,
            mesh=save(key+'_mesh',mesh_sheet),joints=save(key+'_points_before_after',joint_sheet),views=details)
        overviews[key[1:4]].append(cv2.resize(np.hstack(meshes['after']),(1024,310),interpolation=cv2.INTER_AREA))
        print(key,{e:v['visible_mesh_pixels'] for e,v in details.items()},flush=True)
    overview={key:save(f'video{key}_mesh_gallery',np.vstack(imgs)) for key,imgs in overviews.items()}
    archive=OUT/'video34_projection_gallery.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for row in results.values():
            for record in (row['mesh'],row['joints']):
                z.write(RUN/'assets'/record['name'],record['name'])
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==40
        assert all(sha256(z.read(a['name'])).hexdigest()==a['sha256'] for r in results.values()
                   for a in (r['mesh'],r['joints']))
    write(RUN/'evidence/results.json',dict(cases=results,overviews=overview,
        labels_bgr={k:v.tolist() for k,v in zip(CATEGORIES,COLORS)},pairs=len(results),
        threshold_deg=read(ANGLE/'evidence/results.json')['threshold_deg'],
        max_joint_projection_shift_px=max(v['max_shift_px'] for r in results.values() for v in r['views'].values()),
        archive=dict(name=archive.name,sha256=sha(archive)),exit_status=0))


if __name__=='__main__':
    main()
