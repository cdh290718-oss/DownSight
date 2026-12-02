"""Stabilize the spine while retargeting the arms to the previous wrist paths."""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
PREV = RUN.parent/'2026-12-02_video003_v8h_temporal'
sys.path.insert(0,str(PREV))
import smooth as old
from smooth import src, floor, module, read, write, sha, model_rot, rotvec

OUT = ROOT/'outputs/video003_v8h_torso'
SPINE = (3,6,9)
GAIN = .15
LEAN_GAIN = .35
CLAVICLE_CAP = np.deg2rad(15.)

def heading(t):
    # Recover the exact smoothed presentation heading used by the previous clip.
    matrices = []
    for batch in sorted(old.WORK.glob('b[0-9]*')):
        folder = batch/'fit/0'
        with np.load(folder/'selected.npz') as params:
            ids = [r['offset']+2 for r in read(folder/'selected.json')]
            matrices.extend(model_rot(params['delta'][ids]) @ model_rot(params['global0'][ids].reshape(-1,3)))
    return old.smooth_rotations(np.asarray(matrices)[:,None],old.time_weights(t))[:,0]


def fk(local, root, rest, parents):
    rot = [root]
    xyz = [rest[0]]
    for i in range(1,22):
        p = parents[i]
        rot.append(rot[p] @ local[i-1])
        xyz.append(xyz[p]+rot[p]@(rest[i]-rest[p]))
    return np.stack(rot),np.stack(xyz)


def unit(v):
    length=np.linalg.norm(v)
    assert length>1e-10
    return v/length


def swing(a,b):
    a,b=unit(a),unit(b)
    cross=np.cross(a,b)
    dot=np.clip(a@b,-1,1)
    if np.linalg.norm(cross)<1e-10:
        assert dot>0
        return np.eye(3)
    return Rotation.from_rotvec(unit(cross)*np.arctan2(np.linalg.norm(cross),dot)).as_matrix()


def reach(old_rot,old_xyz,local,root,rest,parents,side):
    shoulder,elbow,wrist=(16+side,18+side,20+side)
    rot,xyz=fk(local,root,rest,parents)
    start,goal=xyz[shoulder],old_xyz[wrist]
    u=np.linalg.norm(rest[elbow]-rest[shoulder])
    v=np.linalg.norm(rest[wrist]-rest[elbow])
    # A reachable original wrist can lie just beyond the arm after changing
    # the spine. Use the clavicle's normal rotational degree of freedom first.
    if np.linalg.norm(goal-start)>u+v:
        clav=parents[shoulder]
        arm_base=xyz[clav]
        ray=goal-arm_base
        bone=start-arm_base
        d,r=np.linalg.norm(ray),np.linalg.norm(bone)
        theta=np.arccos(np.clip(unit(ray)@unit(bone),-1.,1.))
        limit=np.arccos(np.clip((d*d+r*r-(u+v)**2)/(2*d*r),-1.,1.))
        turn=min(CLAVICLE_CAP,max(0.,theta-limit))
        axis_turn=np.cross(bone,ray)
        if turn>0 and np.linalg.norm(axis_turn)>1e-10:
            world=Rotation.from_rotvec(unit(axis_turn)*turn).as_matrix()@rot[clav]
            local[clav-1]=rot[parents[clav]].T@world
            rot,xyz=fk(local,root,rest,parents)
            start=xyz[shoulder]
    axis=unit(goal-start)
    length=np.clip(np.linalg.norm(goal-start),abs(u-v)+1e-6,u+v-1e-6)
    end=start+axis*length
    along=(u*u-v*v+length*length)/(2*length)
    # The previous elbow selects the bend direction about the new reach axis.
    radial=old_xyz[elbow]-start
    radial-=axis*(axis@radial)
    mid=start+axis*along+unit(radial)*np.sqrt(max(0.,u*u-along*along))
    humerus=swing(old_xyz[elbow]-old_xyz[shoulder],mid-start) @ old_rot[shoulder]
    forearm=swing(old_xyz[wrist]-old_xyz[elbow],end-mid) @ old_rot[elbow]
    local[shoulder-1]=rot[parents[shoulder]].T @ humerus
    local[elbow-1]=humerus.T @ forearm
    local[wrist-1]=forearm.T @ old_rot[wrist]


def chest_abdomen(template,rest):
    regions={}
    for name,joint in [('chest',9),('abdomen',3)]:
        delta=template-rest[joint]
        mask=(abs(delta[:,0])<.11)&(abs(delta[:,1])<.065)&(delta[:,2]>.055)
        ids=np.flatnonzero(mask)
        assert len(ids)>20
        regions[name]=ids
    assert not np.intersect1d(*regions.values()).size
    return regions


def stats(series):
    # First remove the position and orientation of the pelvis. Also measure
    # internal shape by distances between corresponding pairs of patch vertices.
    patch=np.stack(series['local'])
    i,j=np.triu_indices(patch.shape[1],k=1)
    lengths=np.linalg.norm(patch[:,i]-patch[:,j],axis=-1)
    spread=np.diff(np.percentile(lengths,[5,95],axis=0),axis=0)[0]
    def extent(x):
        return float(1000*np.linalg.norm(np.diff(np.percentile(x,[5,95],axis=0),axis=0)))
    return dict(internal_distance_spread_rms_mm=float(1000*np.sqrt(np.mean(spread**2))),
                pelvis_frame_center_range_mm=extent(patch.mean(axis=1)),
                display_center_range_mm=extent(series['display']))


def render_panel(v,faces,patches,label):
    panels=[]
    for view,coords in [('Front',v),('Side',v@floor.SIDE)]:
        bar=np.full((34,floor.W,3),42,np.uint8)
        cv2.putText(bar,label+' / '+view,(15,23),cv2.FONT_HERSHEY_SIMPLEX,.55,(246,)*3,1,cv2.LINE_AA)
        panels.append(np.vstack((bar,floor.panel(coords,faces,patches))))
    return np.hstack(panels)


def main():
    old.arm_job.early.torch.set_num_threads(1)
    cv2.setNumThreads(1)
    prior=old.OUT/'smoothed_pose.npz'
    assert sha(prior)==read(PREV/'evidence/motion.json')['pose_sha256']
    with np.load(prior) as z:
        poses,roots,t,betas=[z[k] for k in ('pose','global0','pts','betas')]
    assert not np.any(betas) and not np.any(poses[:,21])
    model,_=src.v3.ref.common.setup_model()
    layer=model.layer['neutral'].eval()
    faces=np.asarray(model.face,np.int32)
    rest=(layer.J_regressor@layer.v_template).numpy()
    parents=layer.parents.numpy()
    regions=chest_abdomen(layer.v_template.numpy(),rest)
    patches=np.asarray(read(floor.PATCHES)['neutral_sole_vertex_patches'])
    rotation=model_rot(poses[:,:21])
    new=rotation.copy()
    spine_variation={}
    for j in SPINE:
        track=Rotation.from_matrix(rotation[:,j-1])
        ref=track.mean()
        delta=(ref.inv()*track).as_rotvec()
        new[:,j-1]=(ref*Rotation.from_rotvec(GAIN*delta)).as_matrix()
        spine_variation[str(j)]=float(np.percentile(np.rad2deg(np.linalg.norm(delta,axis=1)),95))
    heads=heading(t)
    floor.SCALE=247
    series={version:{k:dict(local=[],display=[]) for k in regions} for version in ('previous','stable')}
    wrist_error,palm_error,floor_error,pelvis_up=[],[],[],[]
    # A pelvis rotation can be offset by lumbar bending in the fitted motion.
    # Retain a fraction of lean in the displayed floor frame to avoid turning
    # that compensation into a new lean when straightening the spine.
    reference_axes, bases, origins = [],[],[]
    for i,pose in enumerate(poses):
        mesh,j = src.mesh(layer,pose,dict(global0=roots[i],betas=betas))
        _,basis,origin = floor.floor_frame([mesh],patches,heads[i])
        reference_axes.append(unit((j[12]-j[3])@basis))
        bases.append(basis)
        origins.append(origin)
    mean_axis=unit(np.mean(reference_axes,axis=0))
    clearance_before=[]
    result=poses.copy()
    images,comparisons=[],[]
    for i in range(len(t)):
        root=model_rot(roots[i])
        pack=dict(global0=roots[i],betas=betas)
        refrot,refxyz=fk(rotation[i],root,rest,parents)
        now,xyz=fk(new[i],root,rest,parents)
        target=bases[i]@unit((1-LEAN_GAIN)*mean_axis+LEAN_GAIN*reference_axes[i])
        align=swing(xyz[12]-xyz[3],target)
        new[i,2]=root.T@align@now[3]
        now,_=fk(new[i],root,rest,parents)
        new[i,11]=now[9].T @ refrot[12]  # Preserve head/neck orientation.
        for s in range(2):
            reach(refrot,refxyz,new[i],root,rest,parents,s)
        result[i,:21]=rotvec(new[i])
        now,_=fk(model_rot(result[i,:21]),root,rest,parents)
        palm_error.append(np.rad2deg(np.linalg.norm(rotvec(now[20:22]@refrot[20:22].swapaxes(-1,-2)),axis=-1)))
        mesh0,j0=src.mesh(layer,poses[i],pack)
        mesh1,j1=src.mesh(layer,result[i],pack)
        wrist_error.append(np.linalg.norm(j1[20:22]-j0[20:22],axis=-1)*1000)
        basis,origin=bases[i],origins[i]
        v=(mesh1-origin)@basis
        offset=v[:,1].min()
        clearance_before.append(float(offset*1000))
        v[:,1]-=offset
        floor_error.append(abs(v[:,1].min())*1000)
        pelvis_up.append(basis.T@root[:,1])
        for version,mesh,joints in [('previous',mesh0,j0),('stable',mesh1,j1)]:
            for name,ids in regions.items():
                pts=mesh[ids]-joints[0]
                series[version][name]['local'].append(pts@root)
                series[version][name]['display'].append(pts.mean(0)@basis)
        name=f'v003_f{i:04d}.jpg'
        newer=render_panel(v,faces,patches,'Torso stabilized')
        previous=cv2.imread(str(old.OUT/'frames'/name))
        assert previous.shape==newer.shape
        previous[:34]=42
        for x,view in [(0,'Front'),(430,'Side')]:
            cv2.putText(previous,'Previous / '+view,(x+15,23),cv2.FONT_HERSHEY_SIMPLEX,.55,(246,)*3,1,cv2.LINE_AA)
        images.append(OUT/'frames'/name)
        comparisons.append(OUT/'comparison'/name)
        floor.save(images[-1],newer)
        floor.save(comparisons[-1],np.vstack((previous,newer)))
    assert np.max(palm_error)<1e-4
    assert np.max(floor_error)<.01
    values={v:{k:stats(s) for k,s in groups.items()} for v,groups in series.items()}
    up=np.stack(pelvis_up)
    pelvic_tilt=np.rad2deg(np.arccos(np.clip(up[:,1],-1,1)))
    write(RUN/'evidence/motion.json',dict(frames=len(t),source_pose_sha256=sha(prior),gain=GAIN,
          clavicle_cap_deg=float(np.rad2deg(CLAVICLE_CAP)),display_lean_gain=LEAN_GAIN,max_ground_translation_mm=float(np.max(np.abs(clearance_before))),
          baseline_spine_p95_deg=spine_variation,patch_vertex_counts={k:len(ids) for k,ids in regions.items()},
          region_metrics=values,display_pelvis_tilt_p05_p95_deg=np.percentile(pelvic_tilt,[5,95]).tolist(),
          wrist_mm=dict(median=float(np.median(wrist_error)),p95=float(np.percentile(wrist_error,95)),max=float(np.max(wrist_error))),
          max_palm_delta_deg=float(np.max(palm_error)),max_abs_floor_mm=float(np.max(floor_error)),exit_status=0))
    np.savez_compressed(OUT/'pose.npz',pose=result,global0=roots,pts=t,betas=betas)
    av=module('previous_clip_encoder',PREV/'encode.py')
    av.OUT=OUT
    ffdir=Path(read(ROOT/'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    video=old.OUT/'video003_v8h_smoothed.mp4'
    assert sha(video)==read(PREV/'evidence/video.json')['smooth']['sha256']
    source=av.probe(ffdir,video)
    ticks=np.asarray([f['pts'] for f in source['frames']])
    assert np.array_equal(ticks,np.rint(t*60000)) and source['streams'][0]['time_base']=='1/60000'
    end=source['streams'][0]['duration_ts']
    write(RUN/'evidence/video.json',dict(stable=av.encode(ffdir,'video003_torso_stable',images,ticks,end),
          comparison=av.encode(ffdir,'video003_torso_comparison',comparisons,ticks,end)))
    floor.save(RUN/'evidence/comparison.jpg',cv2.imread(str(comparisons[len(t)//2])))

if __name__=='__main__':
    main()
