"""Compare thorax geometry before and after the frozen contour refinement."""
from pathlib import Path
import sys
import cv2
import numpy as np
import torch

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[1]
OUT=ROOT/'outputs/video003_chest_audit_20261129'
sys.path.insert(0,str(RUN.parent/'2026-11-27_video34_elbow_audit'))
import audit as a
from render_result import load_obj

torch.set_num_threads(1)
cv2.setNumThreads(1)
ref=a.original.w.ref
ref.OLD=ref.OUT=ref.compare.OUT=a.OUT
ref.PRIOR=a.PRIOR
ref.cameras=ref.prev.ref.camera_files=ref.prev.base.fit.camera_files=a.cameras
model,camera=ref.prev.ref.common.setup_model()
layer=model.layer['neutral'].eval()
faces=np.asarray(model.face)
weights=layer.lbs_weights.detach().numpy()
rest=layer.v_template.detach().numpy()
rest_joints=(layer.J_regressor@layer.v_template).detach().numpy()
rot=a.original.w.old.mat
strict=ROOT/'outputs/video003_strict_v5_20261127'
head=ROOT/'outputs/video003_v5_headonly_20261128'
cfg=a.read(a.OUT/'fit/0/protocol.json')
folder=a.OUT/'fit/0'
assert a.sha(folder/'prepared.json')==a.read(a.PRIOR/'evidence/inputs.json')['shards']['0']
choices=a.read(folder/'selected.json')
archive=dict(np.load(folder/'selected.npz'))
rows={row['pair']:row for row in a.read(folder/'prepared.json')['items']}
sternum=rest_joints[9]
# Anterior chest vertices in the neutral template, below the neck and clear of the arms.
patch=(np.abs(rest[:,0]-sternum[0])<.11)&(np.abs(rest[:,1]-sternum[1])<.065)&(rest[:,2]>sternum[2]+.055)
center_patch=patch&(np.abs(rest[:,0]-sternum[0])<.025)
assert patch.sum()>20 and center_patch.sum()>5

def relative_chest(v,j,pose,global0):
    world=rot(pose[21])@rot(global0)
    for idx in (2,5,8):
        world=world@rot(pose[idx])
    return (v-j[9])@world

def summary(a,b):
    gap=np.linalg.norm(a-b,axis=1)*1000
    return dict(rms_mm=float(np.sqrt(np.mean(gap**2))),max_mm=float(gap.max()))

records={}
for index in (1,5):
    key=f'v003_{index:02}'
    rec=next(x for x in choices if x['pair']==key)
    i=rec['offset']+2
    orig={k:archive[k][i] for k in ('body_pose','global0','betas','delta','translation')}
    body_path=a.OUT/'poses'/f'{key}.npz'
    body_receipt=a.read(a.PRIOR/'evidence'/f'{key}.json')
    assert a.sha(body_path)==body_receipt['pose_hash'] and body_receipt['selected']=='adam'
    raw=dict(np.load(body_path))
    assert not raw['betas'].any()
    v5=dict(np.load(strict/'poses'/f'{key}_v5.npz'))
    final=dict(np.load(head/'poses'/f'{key}.npz'))
    assert np.array_equal(raw['locked'][:19],v5['locked'][:19])
    assert np.array_equal(raw['locked'][21:23],v5['locked'][21:23])
    assert np.array_equal(raw['betas'],v5['betas']) and np.array_equal(raw['betas'],final['betas'])
    frame=ref.FixedFeet(key,rows[key],orig,model,camera,cfg)
    replay,_=frame.descend(frame.v3,False,True,'same_with_outline')
    assert np.array_equal(replay.numpy(),raw['locked'])
    control,_=frame.descend(frame.v3,False,False,'same_without_outline')
    poses={'v3':frame.v3.numpy(),'no_outline':control.numpy(),'v4':raw['locked'],'strict_v5':v5['locked'],'headonly':final['locked']}
    vs={};chest={};params={}
    for label,pose in poses.items():
        v,j=a.pack_pose(layer,raw,pose)
        vs[label]=v
        chest[label]=relative_chest(v,j,pose,raw['global0'])
        params[label]=dict(spine_local_rotvec_deg=np.rad2deg(pose[[2,5,8]]).tolist(),
                           collar_shoulder_rotvec_deg=np.rad2deg(pose[[12,13,15,16]]).tolist())
    assert a.sha(head/'export'/f'{key}.obj')==a.read(RUN.parent/'2026-11-28_video003_v5_headonly/evidence'/f'{key}.json')['obj_sha256']
    obj,ff=load_obj(head/'export'/f'{key}.obj')
    assert np.array_equal(ff,faces) and np.max(abs(obj-vs['headonly']))<1e-8
    root=rot(raw['locked'][21])@rot(raw['global0'])
    picks=['v3','no_outline','v4','headonly']
    tiles=[]
    for basis in (root,root@rot([0,np.pi/2,0])):
        joint=np.concatenate([vs[s][patch]@basis for s in picks])
        mid=(joint.min(0)+joint.max(0))/2
        tiles.append(np.hstack([a.title(a.free_render(vs[s],faces,basis,mid,920)[120:352],s) for s in picks]))
    assert cv2.imwrite(str(RUN/'assets'/f'{key}_chest.jpg'),np.vstack(tiles))
    diagnostic={'v3':vs['v3']}
    diagnostic_chest={'v3':chest['v3']}
    for label,indices in [('neutral_spine',[2,5,8]),('neutral_shoulders',[12,13,15,16]),('neutral_pose',list(range(21)))]:
        pose=poses['v3'].copy()
        pose[indices]=0
        v,j=a.pack_pose(layer,raw,pose)
        diagnostic[label]=v
        diagnostic_chest[label]=relative_chest(v,j,pose,raw['global0'])
    saved=layer.posedirs.clone()
    with torch.no_grad():
        layer.posedirs.zero_()
        try:
            v,j=a.pack_pose(layer,raw,poses['v3'])
        finally:
            layer.posedirs.copy_(saved)
    diagnostic['no_pose_correctives']=v
    diagnostic_chest['no_pose_correctives']=relative_chest(v,j,poses['v3'],raw['global0'])
    images=[]
    for label,points in diagnostic_chest.items():
        scene=points.copy()
        for basis,title_name in [(np.eye(3),'Front'),(rot([0,np.pi/2,0]),'Side')]:
            mid=(chest['v3'][patch]@basis).mean(0)
            tile=a.free_render(scene,faces,basis,mid,920)[120:352]
            images.append(a.title(tile,label+' | '+title_name))
    assert cv2.imwrite(str(RUN/'assets'/f'{key}_geometry.jpg'),np.vstack([np.hstack(images[::2]),np.hstack(images[1::2])]))
    ablation={}
    for label,points in diagnostic_chest.items():
        delta=(points[center_patch,2]-chest['v3'][center_patch,2])*1000
        ablation[label]=dict(summary(chest['v3'][patch],points[patch]),center_forward_mean_mm=float(delta.mean()))
    summaries={}
    for n,m in [('strict_v5','headonly'),('v4','strict_v5'),('v3','v4'),('no_outline','v4')]:
        diff=chest[m][center_patch,2]-chest[n][center_patch,2]
        summaries[f'{n}_to_{m}']=dict(summary(chest[n][patch],chest[m][patch]),center_forward_mean_mm=float(1000*diff.mean()))
    records[key]=dict(comparisons=summaries,params=params,ablation=ablation,
        screenshot=2 if index==1 else 1,beta_l2=float(np.linalg.norm(raw['betas'])),
        optimization=frame.logs,contour_scores=body_receipt['choice_scores'])
    print(key,summaries,params,flush=True)
a.write(RUN/'evidence/results.json',dict(cases=records,patch_vertices=int(patch.sum()),center_patch_vertices=int(center_patch.sum()),exit_status=0))
