"""Encode all v9h frames, then produce the standing-gesture presentation."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[1]
OUT=ROOT/'outputs/video003_v9h_full'
sys.path.insert(0,str(ROOT/'runs/2026-12-02_video003_standing_gesture'))
import standing
from standing import torso, floor, src, model_rot, rotvec
from egosmplx_pipeline.golden_d_views import render_floor_views, floor_frame
read=torso.read
sha=torso.sha

def main():
    torso.old.arm_job.early.torch.set_num_threads(1)
    cv2.setNumThreads(1)
    rows=read(OUT/'all/evidence/frames.json')
    assert len(rows)==792
    t=np.array([r['pts_s'] for r in rows])
    model,_=src.v3.ref.common.setup_model()
    layer=model.layer['neutral'].eval()
    faces=np.asarray(model.face,np.int32)
    parents=layer.parents.numpy()
    rest=(layer.J_regressor@layer.v_template).numpy()
    roots=[];poses=[];betas=[];origins=[];bases=[]
    images=[]
    for i,row in enumerate(rows):
        batch=(ROOT/'outputs/video003_v8h_5s'/f'b{i//20*20:04d}' if i<290 else OUT/f'b{290+(i-290)//20*20:04d}')
        meta=read(OUT/'v9h_logs'/f'{i:04d}.json')
        receipt=ROOT/meta['receipt']
        data=read(receipt)
        pose=np.load(receipt.parent/'v9h.npy')
        assert sha(receipt.parent/'v9h.npy')==data['v9h_sha256']
        selected=read(batch/'fit/0/selected.json')
        index=next(x['offset']+2 for x in selected if x['pair']==row['pair'])
        with np.load(batch/'fit/0/selected.npz') as params:
            pack={k:params[k][index] for k in ('betas','global0')}
            raw_delta=params['delta'][index]
        v,_=src.mesh(layer,pose,pack)
        heading=src.mat(raw_delta)@src.mat(pack['global0'])
        aligned,basis,origin=floor_frame([v],heading)
        path=OUT/'raw_frames'/(row['pair']+'.jpg')
        image=render_floor_views({'v9h':v},faces,heading)
        assert cv2.imwrite(str(path),image,[cv2.IMWRITE_JPEG_QUALITY,94])
        roots.append(src.mat(pose[21])@src.mat(pack['global0']))
        poses.append(pose);betas.append(pack['betas']);bases.append(basis);origins.append(origin);images.append(path)
        if i%100==0:print('render',i,flush=True)
    poses=np.stack(poses);roots=np.stack(roots);betas=np.stack(betas)
    assert np.allclose(betas,betas[0])
    encoder=torso.module('full_encoder',ROOT/'runs/2026-12-02_video003_v8h_temporal/encode.py')
    encoder.OUT=OUT
    bins=Path(read(ROOT/'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    ticks=np.rint(t*60000).astype(int)
    source=next((ROOT/'data/realdata/session_20261108_180008/videos/left_lower').glob('*_003.mp4'))
    end=int(encoder.probe(bins,source)['streams'][0]['duration_ts'])
    result={'original':encoder.encode(bins,'video003_v9h_original',images,ticks,end)}
    (OUT/'original_video.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Original video complete',flush=True)
    means=layer.pose_mean.numpy().reshape(-1,3)[25:]
    weights=torso.old.time_weights(t)
    smooth,rootvec,view,_,_=torso.old.smooth_poses(poses,roots,roots,parents,means,weights)
    # Keep a small fraction of the clip-wide reference stance, with arm
    # orientations retargeted to preserve the gesture relative to the shoulders.
    local=model_rot(smooth[:,:21])
    rotations=model_rot(rootvec)
    bases=np.stack(bases)
    display_roots=bases.swapaxes(-1,-2)@rotations
    support=np.array(standing.LEGS+standing.SPINE)-1
    ref=standing.typical_frame(np.concatenate([display_roots[:,None],local[:,support]],axis=1))
    new_roots=standing.near_reference(display_roots,display_roots[ref],standing.FRACTION['root'])
    new=local.copy()
    for ids,name in [(standing.LEGS,'legs'),(standing.SPINE,'spine'),([12,15],'neck_head'),([13,14],'clavicles')]:
        ix=np.array(ids)-1
        new[:,ix]=standing.near_reference(local[:,ix],local[ref,ix],standing.FRACTION[name])
    ref_v,_=src.mesh(layer,smooth[ref],dict(global0=rootvec[ref],betas=betas[ref]))
    ref_v=(ref_v-origins[ref])@bases[ref]
    patches=standing.np.asarray(read(floor.PATCHES)['neutral_sole_vertex_patches'])
    foot=ref_v[patches].mean(axis=(0,1,2))[[0,2]]
    floor.SCALE=225
    paths=[]
    for i,row in enumerate(rows):
        prior,_=torso.fk(local[i],display_roots[i],rest,parents)
        current,_=torso.fk(new[i],new_roots[i],rest,parents)
        for j in standing.ARM:
            new[i,j-1]=current[parents[j]].T@prior[j]
            current[j]=prior[j]
        pose=smooth[i].copy()
        pose[:21]=rotvec(new[i]);pose[21:23]=0.
        v,_=src.mesh(layer,pose,dict(global0=rotvec(new_roots[i]),betas=betas[i]))
        offset=np.zeros(3)
        offset[[0,2]]=foot-v[patches].mean(axis=(0,1,2))[[0,2]]
        offset[1]=-v[:,1].min()
        v+=offset
        image=torso.render_panel(v,faces,patches,'Standing gesture')
        path=OUT/'standing_frames'/(row['pair']+'.jpg')
        assert cv2.imwrite(str(path),image,[cv2.IMWRITE_JPEG_QUALITY,94])
        paths.append(path)
    result['standing']=encoder.encode(bins,'video003_v9h_standing',paths,ticks,end)
    (OUT/'videos.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Standing video complete',flush=True)

if __name__=='__main__':main()
