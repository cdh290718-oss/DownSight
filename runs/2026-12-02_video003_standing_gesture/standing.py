"""Retarget the arm gesture onto one gently moving standing pose in floor coordinates."""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[1]
PREVIOUS=RUN.parent/'2026-12-02_video003_v8h_torso'
OUT=ROOT/'outputs/video003_standing_gesture'
sys.path.insert(0,str(PREVIOUS))
import torso
from torso import floor,src,read,write,sha,model_rot,rotvec

LEGS=[1,2,4,5,7,8,10,11]
SPINE=[3,6,9]
ARM=[16,17,18,19,20,21]
FRACTION=dict(root=.07,legs=.04,spine=.12,neck_head=.25,clavicles=.30)
# Heights above the rendered foot plane expressed as fractions of reference height.
BANDS=dict(chest=(.72,.79),abdomen=(.55,.63),thigh=(.34,.46),shin=(.12,.25))


def near_reference(track,ref,fraction):
    delta=rotvec(ref.swapaxes(-1,-2)@track)
    return ref@model_rot(delta*fraction)


def typical_frame(rotations):
    # An actual frame whose supporting joints are nearest the clip means.
    ref=torso.old.smooth_rotations(rotations,np.ones((1,len(rotations)))/len(rotations))[0]
    delta=rotvec(ref.swapaxes(-1,-2)@rotations)
    return int(np.argmin(np.mean(np.sum(delta*delta,axis=-1),axis=1)))


def patch_edges(faces,weights):
    groups=[[0,3,6,9],[1,4,7,10],[2,5,8,11]]
    labels=weights[faces].mean(axis=1).argmax(axis=-1)
    out=[]
    for joints in groups:
        f=faces[np.isin(labels,joints)]
        edges=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
        out.append(np.unique(np.sort(edges,axis=1),axis=0))
    return out


def outline(v,edges,height):
    curves={}
    for view,coords in [('front',v),('side',v@floor.SIDE)]:
        screen=floor.project(coords)
        values=[]
        for area,(lo,hi) in BANDS.items():
            groups=edges[:1] if area in ('chest','abdomen') else edges[1:]
            bounds=[]
            for group in groups:
                a,b=screen[group[:,0]],screen[group[:,1]]
                for h in np.linspace(lo,hi,9):
                    y=floor.CY-height*h
                    cross=(a[:,1]>y)!=(b[:,1]>y)
                    u,w=a[cross],b[cross]
                    assert len(u)>0,(area,view,h)
                    x=u[:,0]+(y-u[:,1])*(w[:,0]-u[:,0])/(w[:,1]-u[:,1])
                    bounds.extend((x.min(),x.max()))
            values.append(np.array(bounds))
        curves[view]=values
    return curves


def ranges(values):
    return np.percentile(values,95,axis=0)-np.percentile(values,5,axis=0)


def main():
    torso.old.arm_job.early.torch.set_num_threads(1)
    cv2.setNumThreads(1)
    floor.SCALE=247
    pose_file=torso.OUT/'pose.npz'
    movie=torso.OUT/'video003_torso_stable.mp4'
    assert sha(movie)==read(PREVIOUS/'evidence/video.json')['stable']['sha256']
    with np.load(pose_file) as z:
        poses,roots,t,betas=[z[k] for k in ('pose','global0','pts','betas')]
    with np.load(torso.old.OUT/'smoothed_pose.npz') as z:
        base=z['pose']
        assert np.array_equal(roots,z['global0']) and np.array_equal(t,z['pts'])
    assert np.max(abs(poses[:,21]))==0 and not betas.any()
    model,_=src.v3.ref.common.setup_model()
    layer=model.layer['neutral'].eval()
    faces=np.asarray(model.face,np.int32)
    parents=layer.parents.numpy()
    rest=(layer.J_regressor@layer.v_template).numpy()
    patches=np.asarray(read(floor.PATCHES)['neutral_sole_vertex_patches'])
    edges=patch_edges(faces,layer.lbs_weights.numpy())
    bases,origins=[],[]
    for i,heading in enumerate(torso.heading(t)):
        verts,_=src.mesh(layer,base[i],dict(global0=roots[i],betas=betas))
        _,basis,origin=floor.floor_frame([verts],patches,heading)
        bases.append(basis)
        origins.append(origin)
    old_roots=np.stack(bases).swapaxes(-1,-2)@model_rot(roots)
    local=model_rot(poses[:,:21])
    supporting=np.array(LEGS+SPINE)-1
    ref=typical_frame(np.concatenate([old_roots[:,None],local[:,supporting]],axis=1))
    new_roots=near_reference(old_roots,old_roots[ref],FRACTION['root'])
    new=local.copy()
    for ids,name in [(LEGS,'legs'),(SPINE,'spine'),([12,15],'neck_head'),([13,14],'clavicles')]:
        ix=np.array(ids)-1
        new[:,ix]=near_reference(local[:,ix],local[ref,ix],FRACTION[name])
    support,_=src.mesh(layer,poses[ref],dict(global0=roots[ref],betas=betas))
    vref=(support-origins[ref])@bases[ref]
    height=floor.CY-floor.project(vref)[:,1].min()
    foot_xz=vref[patches].mean(axis=(0,1,2))[[0,2]]
    outlines={'previous':[],'standing':[]}
    joints={k:[] for k in outlines}
    feet={k:[] for k in outlines}
    images,comparison=[],[]
    palm_delta=[]
    result=poses.copy()
    global0=rotvec(new_roots)
    for i in range(len(t)):
        prior_rot,_=torso.fk(local[i],old_roots[i],rest,parents)
        # Keep upper-arm, forearm and palm orientations in display coordinates.
        # Changes in stance may move the shoulder as a whole.
        stable_rot,_=torso.fk(new[i],new_roots[i],rest,parents)
        for j in ARM:
            parent=parents[j]
            new[i,j-1]=stable_rot[parent].T@prior_rot[j]
            stable_rot[j]=prior_rot[j]
        result[i,:21]=rotvec(new[i])
        result[i,22]=0.
        check,_=torso.fk(model_rot(result[i,:21]),model_rot(global0[i]),rest,parents)
        palm_delta.extend(np.rad2deg(np.linalg.norm(rotvec(check[20:22]@prior_rot[20:22].swapaxes(-1,-2)),axis=-1)))
        v,j=src.mesh(layer,result[i],dict(global0=global0[i],betas=betas))
        shift=np.zeros(3)
        shift[[0,2]]=foot_xz-v[patches].mean(axis=(0,1,2))[[0,2]]
        shift[1]=-v[:,1].min()
        result[i,22]=shift
        v=v+shift
        j=j+shift
        mesh,raw=src.mesh(layer,poses[i],dict(global0=roots[i],betas=betas))
        prev=(mesh-origins[i])@bases[i]
        raw=(raw-origins[i])@bases[i]
        offset=prev[:,1].min()
        prev[:,1]-=offset
        raw[:,1]-=offset
        for version,verts,skel in [('previous',prev,raw),('standing',v,j)]:
            outlines[version].append(outline(verts,edges,height))
            joints[version].append(skel[:22])
            feet[version].append(verts[patches].mean(axis=(1,2)))
        name=f'v003_f{i:04d}.jpg'
        image=torso.render_panel(v,faces,patches,'Standing gesture')
        older=cv2.imread(str(torso.OUT/'frames'/name))
        assert older.shape==image.shape
        if i in (0,ref,len(t)-1):
            # Verify the reconstructed previous display against its archived JPEG.
            probe=torso.render_panel(prev,faces,patches,'Torso stabilized')
            _,jpg=cv2.imencode('.jpg',probe,[cv2.IMWRITE_JPEG_QUALITY,94])
            assert np.array_equal(cv2.imdecode(jpg,cv2.IMREAD_COLOR),older)
        images.append(OUT/'frames'/name)
        comparison.append(OUT/'comparison'/name)
        floor.save(images[-1],image)
        floor.save(comparison[-1],np.vstack((older,image)))
    metrics={}
    for name,curves in outlines.items():
        measures={view:{area:float(ranges(np.stack([c[view][k] for c in curves])).mean())
                        for k,area in enumerate(BANDS)} for view in ('front','side')}
        sk=np.stack(joints[name])
        def excursion(a):
            return (1000*np.linalg.norm(ranges(a),axis=-1)).tolist()
        metrics[name]=dict(outline_px=measures,foot_center_range_mm=excursion(feet[name]),
                           shoulder_relative_wrist_range_mm=excursion(sk[:,20:22]-sk[:,16:18]),
                           display_wrist_range_mm=excursion(sk[:,20:22]))
    for v in ('front','side'):
        for region in BANDS:
            assert metrics['standing']['outline_px'][v][region]<metrics['previous']['outline_px'][v][region]
    oldj,newj=(np.stack(joints[k]) for k in ('previous','standing'))
    arm_error=(newj[:,20:22]-newj[:,16:18])-(oldj[:,20:22]-oldj[:,16:18])
    assert np.max(np.linalg.norm(arm_error,axis=-1))<1e-5 and max(palm_delta)<1e-4
    np.savez_compressed(OUT/'standing_pose.npz',pose=result,global0=global0,pts=t,betas=betas)
    write(RUN/'evidence/motion.json',dict(frames=len(t),reference_index=ref,reference_pts_s=t[ref],
        retained_fractions=FRACTION,sample_height_fractions=BANDS,display_scale_px_m=floor.SCALE,
        region_metrics=metrics,max_wrist_shoulder_vector_error_mm=float(1000*np.max(np.linalg.norm(arm_error,axis=-1))),
        max_display_palm_error_deg=float(max(palm_delta)),source_pose_sha256=sha(pose_file),
        source_video_sha256=sha(movie),output_pose_sha256=sha(OUT/'standing_pose.npz')))
    av=torso.module('standing_clip_encoder',torso.PREV/'encode.py')
    av.OUT=OUT
    bins=Path(read(ROOT/'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    probe=av.probe(bins,movie)
    ticks=np.asarray([f['pts'] for f in probe['frames']])
    assert np.array_equal(np.rint(t*60000),ticks) and probe['streams'][0]['time_base']=='1/60000'
    end=probe['streams'][0]['duration_ts']
    write(RUN/'evidence/video.json',dict(standing=av.encode(bins,'video003_standing_gesture',images,ticks,end),
        comparison=av.encode(bins,'video003_standing_comparison',comparison,ticks,end)))
    preview=np.hstack([cv2.resize(cv2.imread(str(comparison[k])),None,fx=.5,fy=.5,
                                  interpolation=cv2.INTER_AREA) for k in [0,len(t)//2,len(t)-1]])
    floor.save(RUN/'evidence/comparison.jpg',preview)

if __name__=='__main__':
    main()
