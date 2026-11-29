"""Track identical rest-mesh wrist contours through four poses and two skinning controls."""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

RUN=Path(__file__).resolve().parent
GATED=RUN.parent/'2026-11-29_video34_dv3_wrist_gated'
sys.path.insert(0,str(GATED))
import render_results as gate
from smplx.lbs import batch_rigid_transform,batch_rodrigues

src=gate.src
read,sha,write=gate.read,gate.sha,gate.write
OFFSETS_MM=(-20,-15,-10,-5,0,5,10,15,20)
KEYS=('v004_07','v004_09')


def unit(d):
    return d/np.linalg.norm(d)


def section(rest,faces,origin,axis,offset_mm):
    signed=(rest-origin)@axis-offset_mm/1000
    graph={}
    distances=signed[faces]
    active=faces[(distances.min(axis=1)<0)&(distances.max(axis=1)>0)]
    for face in active:
        a,b,c=face.tolist()
        crossing=[tuple(sorted(edge)) for edge in ((a,b),(b,c),(c,a))
                  if signed[edge[0]]*signed[edge[1]]<0]
        if crossing:
            assert len(crossing)==2
            p,q=crossing
            graph.setdefault(p,[]).append(q)
            graph.setdefault(q,[]).append(p)
    assert graph and all(len(v)==2 for v in graph.values())
    remaining=set(graph)
    loops=[]
    while remaining:
        first=min(remaining)
        route=[first]
        previous,current=first,graph[first][0]
        while current!=first:
            route.append(current)
            nxt=next(x for x in graph[current] if x!=previous)
            previous,current=current,nxt
        loops.append(np.array(route))
        remaining.difference_update(route)
    edges=min(loops,key=lambda seq:np.linalg.norm(rest[seq].mean(axis=(0,1))-origin))
    a,b=edges.T
    fraction=(signed[a]/(signed[a]-signed[b]))[:,None]
    return a,b,fraction


def contour(vertices,cut):
    a,b,t=cut
    return vertices[a]*(1-t)+vertices[b]*t


def metrics(points):
    p=(points-points.mean(0))*1000
    n=np.linalg.svd(p,full_matrices=False)[2]
    q=p@n[:2].T
    area=np.linalg.norm(np.cross(p,np.roll(p,-1,axis=0)).sum(0))*.5
    hull=cv2.convexHull(q.astype('f'))
    (w,h)=cv2.minAreaRect(hull)[1]
    return dict(area_mm2=float(area), minor_span_mm=float(min(w,h)),equivalent_diameter_mm=float(2*np.sqrt(area/np.pi)),
        perimeter_mm=float(np.linalg.norm(p-np.roll(p,-1,axis=0),axis=1).sum()))


def factors(layer,pose,pack):
    t=lambda z:torch.as_tensor(z,dtype=torch.float32).reshape(1,-1)
    zero=lambda d: t(np.zeros(d))
    f=layer(global_orient=t(pack['global0']),betas=t(pack['betas']),body_pose=t(pose[:21]),
            left_hand_pose=t(pose[23:38]),right_hand_pose=t(pose[38:]),expression=zero(10),
            jaw_pose=zero(3),leye_pose=zero(3),reye_pose=zero(3),return_full_pose=True)
    assert not pack['betas'].any()
    rest=layer.v_template[None]
    joint=(layer.J_regressor@rest[0])[None]
    r=batch_rodrigues(f.full_pose.reshape(-1,3)).reshape(1,-1,3,3)
    offset=((r[:,1:]-torch.eye(3)).reshape(1,-1)@layer.posedirs).reshape(-1,3)
    j,A=batch_rigid_transform(r,joint,layer.parents)
    T=(layer.lbs_weights@A[0].reshape(-1,16)).reshape(-1,4,4)
    root=f.joints[0,0].numpy()
    D=src.mat(pose[21])
    def apply(offsets):
        body=((T[:,:3,:3]@(rest[0]+offsets)[:,:,None])[:,:,0]+T[:,:3,3]).numpy()
        return (body-root)@D.T+root+pose[22]
    exact=(f.vertices[0].numpy()-root)@D.T+root+pose[22]
    assert np.max(np.abs(apply(offset)-exact))<2e-6
    return offset,apply,(D@A[0,:,:3,:3].numpy()),exact


def angle_decomposition(before, after, axis):
    Q=Rotation.from_matrix(after@before.T)
    q=Q.as_quat()
    axial=axis*np.dot(q[:3],axis)
    twist=Rotation.from_quat(np.r_[axial,q[3]])
    swing=Q*twist.inv()
    info=dict(total_deg=float(np.rad2deg(Q.magnitude())), axial_deg=float(np.rad2deg(twist.magnitude())),
              swing_deg=float(np.rad2deg(swing.magnitude())))
    return info,twist.as_matrix(),swing.as_matrix()


def render(key,side,variants,faces,labels,bases):
    idx,inv=np.unique(faces,return_inverse=True)
    f=inv.reshape(faces.shape)
    strips=[]
    for basis in bases:
        q=np.vstack([p[idx] for p in variants])@basis
        center=(q.max(0)+q.min(0))/2
        scale=min(320/max(np.ptp(q[:,0]),1e-6),445/max(np.ptp(q[:,1]),1e-6))
        views=[]
        for mesh,label in zip(variants,labels):
            tile=src.free_render(mesh[idx],f,basis,center,scale)
            tile=cv2.copyMakeBorder(tile,34,0,0,0,cv2.BORDER_CONSTANT,value=src.DARK)
            src.text(tile,side+'  '+label,(10,22),.54)
            views.append(tile)
        strips.append(np.hstack(views))
    path=RUN/'assets'/f'{key}_{side}.jpg'
    assert cv2.imwrite(str(path),np.vstack(strips),[cv2.IMWRITE_JPEG_QUALITY,93])
    return sha(path)


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    poses,receipts=gate.inputs()
    history=read(GATED/'evidence/results.json')
    pred=read(GATED/'evidence/hands.json')['samples']
    assert receipts==read(GATED/'evidence/wrists.json')['fits']
    model,_=src.v3.ref.common.setup_model()
    layer=model.layer['neutral'].eval()
    all_faces=np.asarray(model.face,np.int32)
    rest=layer.v_template.numpy().astype(float)
    restj=(layer.J_regressor@layer.v_template).numpy().astype(float)
    mean=layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral=np.zeros((53,3),np.float32)
    neutral[23:]=-mean
    _,j_ref=src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    src.OUT=gate.OUT
    results={}
    for key in KEYS:
        p=poses[key]
        before,pack,transforms=p['body'],p['pack'],p['views']
        world=[src.mat(before[21])@src.mat(pack['global0'])]
        for z in range(1,22):
            world.append(world[int(layer.parents[z])]@src.mat(before[z-1]))
        fitted,_=src.attach(before,layer,mean,j_ref,transforms,gate.receipts_for_attachment(key,pred[key]),key,world)
        plain,plain_j=src.mesh(layer,before,pack)
        actual,j=src.mesh(layer,fitted,pack)
        obj=history['cases'][key]['obj']
        path=gate.OUT/'export'/obj['name']
        assert sha(path)==obj['sha256']
        vv,ff=src.load_obj(path)
        assert np.array_equal(ff,all_faces) and np.max(np.abs(actual-vv))<1e-8
        assert np.max(np.abs(j[:22]-plain_j[:22]))<1e-6
        with torch.no_grad():
            o0,apply0,A0,verify0=factors(layer,before,pack)
        assert np.max(np.abs(verify0-plain))<1e-8
        for i,side in enumerate(src.SIDES):
            w=20+i
            e=18+i
            axis=unit(restj[w]-restj[e])
            pivot=j[w]
            rest_dist=np.linalg.norm(rest-restj[w],axis=1)
            near_faces=all_faces[(rest_dist[all_faces]<.095).all(1)]
            assert len(near_faces)
            wrist_only=before.copy()
            wrist_only[w-1]=fitted[w-1]
            fingers_only=before.copy()
            fingers=slice(23+15*i,38+15*i)
            fingers_only[fingers]=fitted[fingers]
            with torch.no_grad():
                ow,applyw,Aw,verifyw=factors(layer,wrist_only,pack)
            assert np.max(np.abs(verifyw-src.mesh(layer,wrist_only,pack)[0]))<1e-8
            a=unit(plain_j[w]-plain_j[e])
            pose_delta,axial,swing=angle_decomposition(A0[w],Aw[w],a)
            split={}
            for name,R in (('axial_only',axial),('swing_only',swing)):
                x=before.copy()
                x[w-1]=src.rv(src.mat(before[w-1])@A0[w].T@R@A0[w])
                split[name]=src.mesh(layer,x,pack)[0]
            variants=dict(baseline=plain, fingers_only=src.mesh(layer,fingers_only,pack)[0],
                wrist_only=verifyw, final=vv, wrist_weights_only=applyw(o0), wrist_correctives_only=apply0(ow), **split)
            profiles={}
            R=Aw[w]@A0[w].T
            control=(plain-pivot)@R.T+pivot
            assert np.max(np.abs(R@R.T-np.eye(3)))<2e-6
            considered=dict(variants, rigid=control)
            for mm in OFFSETS_MM:
                cut=section(rest,all_faces,restj[w],axis,mm)
                profiles[str(mm)]={name:metrics(contour(vertices,cut)) for name,vertices in considered.items()}
                b=profiles[str(mm)]
                assert abs(b['rigid']['area_mm2']-b['baseline']['area_mm2'])<.005
            front=src.palm_basis(plain_j[src.HAND_JOINTS[i]])
            labels=('D v3','Fingers only','Wrist only','Wrist + fingers')
            render_sha=render(key,side,[variants[n] for n in ('baseline','fingers_only','wrist_only','final')],
                              near_faces,labels,(front,front@src.mat([0.,np.pi/2,0.])))
            results[f'{key}_{side}']=dict(status=pred[key][side]['status'],pose_delta=pose_delta,
                sections=profiles,render_sha256=render_sha,original_obj_sha256=obj['sha256'])
            print(key,side,pose_delta, {n:round(x['equivalent_diameter_mm'],2) for n,x in profiles['0'].items()},flush=True)
    write(RUN/'evidence/results.json',dict(profiles=results,body_selected=receipts[1]['selected_sha256'],exit_status=0))


if __name__=='__main__':
    main()
