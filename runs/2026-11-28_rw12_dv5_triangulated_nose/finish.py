"""Run the archived Dv3 candidates, Dv4 contour refinement and Dv5 hands."""
import sys
from pathlib import Path
import cv2
import numpy as np
import torch

RUN=Path(__file__).resolve().parent
sys.path.insert(0,str(RUN.parent/'2026-11-28_rw12_head_contour_only'))
from body_only import v3
sys.path.insert(0,str(RUN))
from nose_body import ROOT, OUT, NoseProblem, bind, camera_paths, read, write, sha

sys.path.insert(0,str(RUN.parent/'2026-11-25_floor24_foot_lock'))
from lock import FixedFeet, FEET, WEIGHT, search, prev, compare, from_branch, guard

sys.path.insert(0,str(RUN.parent/'2026-11-27_wrist_only_default'))
import wrist_only as w

BODY=RUN.parent/'2026-11-25_frozen100_fingers'
SEG=RUN.parent/'2026-11-25_frozen100_outline'
SIDES=('left','right')


def main(index):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    sys.addaudithook(guard)
    bind()
    compare.OUT=ROOT/'outputs/frozen100_outline_20261125'
    cfg=read(OUT/'protocol.json')
    inputs=read(RUN/'evidence/inputs.json')
    assert sha(OUT/'protocol.json')==inputs['protocol_sha256']
    assert sha(OUT/'prepared.json')==inputs['prepared_sha256']
    fit=read(OUT/'fit_complete.json')
    assert fit['steps']==20000
    row=read(OUT/'prepared.json')['items'][index]
    key=row['pair']
    assert fit['ids'][index][0]==key
    with np.load(OUT/'budget_20000.npz') as f: raw=dict(f)
    assert raw['selected_step'][index]>=0
    start={k:raw[k][index].copy() for k in search.FIELDS}
    seed={k:v.copy() for k,v in start.items()}
    model,camera=v3.ref.common.setup_model()
    layer=model.layer['neutral'].eval()
    cameras=[read(p) for p in camera_paths()]
    adapters=[c['input_adapter'] for c in cameras]
    photos=ROOT/'outputs/rw12_headonly_20261128/images'
    photo_names=[photos/f'{key}_{side}.png' for side in SIDES]
    seg=read(SEG/'evidence/segmentation.json')['eyes']
    for side,photo in zip(SIDES,photo_names):
        id=f'{key}_{side}'
        assert sha(photo)==seg[id]['image_sha256']
        assert sha(compare.OUT/'seg'/f'{id}.npy')==seg[id]['sampled_sha256']
    images=[cv2.imread(str(photo)) for photo in photo_names]
    with torch.no_grad():
        options=v3.wrist.frame_candidates(row,raw,index,model,camera,images,adapters,cfg)
        for (s,e,_),opts in zip(v3.wrist.ARMS,options):
            seed['body_pose'][[s-1,e-1]]=min(opts,key=lambda o:o['loss'])['pose']
        branches,probes=search.frame(row,seed,start,model,camera,cfg)
        assert abs(branches[0]['loss']-raw['loss'][index])<2e-6
        original=dict(start,**min(branches,key=lambda r:r["loss"]))
    frame=FixedFeet(key,row,original,model,camera,cfg)
    assert not frame.v3[FEET].any() and not frame.v3[23:].any()
    evolved,_=frame.descend(frame.v3,False,True,'v3')
    state=dict(original, body_pose=evolved[:21].numpy(),delta=evolved[21].numpy(),translation=evolved[22].numpy())
    with torch.no_grad():
        new,new_probes=search.frame(row,state,state,model,camera,cfg)
        pool={'v3':frame.v3,'adam':evolved}
        pool.update({'v3_'+b['name']:from_branch(frame.v3,b) for b in branches})
        pool.update({'new_'+b['name']:from_branch(evolved,b) for b in new})
        scores={}
        for tag,x in pool.items():
            v,j,loss,ok=frame.state(x)
            if ok:
                scores[tag]=float(loss+WEIGHT*frame.observed(v)[0])
        winner=min(scores,key=scores.get)
    body=pool[winner].numpy()
    pack=dict(locked=body,global0=start['global0'],betas=start['betas'])
    assert not body[[11,14]].any() and not pack['betas'].any()
    w.prior.RUN,w.prior.OUT,w.prior.KEYS=RUN,OUT,(key,)
    means=layer.pose_mean.detach().numpy().reshape(-1,3)[25:]
    neutral=np.zeros_like(body)
    neutral[23:]=-means
    _,rest=w.old.mesh(layer,neutral,dict(pack,global0=np.zeros(3)))
    world=[w.old.mat(body[21])@w.old.mat(pack['global0'])]
    for n in range(1,22):
        world.append(world[int(layer.parents[n])]@w.old.mat(body[n-1]))
    transforms=[np.array(row['inputs']['views'][s]['camera']['left_to_view']) for s in SIDES]
    def project(points):
        return np.stack([w.old.projection(points@t[:3,:3].T+t[:3,3],c) for t,c in zip(transforms,cameras)])
    from body_start import PRED
    nose_inputs=read(RUN.parent/'2026-11-28_rw12_headonly/evidence/inputs.json')
    assert sha(PRED)==nose_inputs['body_prediction']
    pred={p['image_sha256']:p['xy'] for p in read(PRED)}
    all_points=np.stack([pred[sha(photo)] for photo in photo_names])
    order=np.array([41]+[n for a in range(21,41,4) for n in range(a+3,a-1,-1)])
    final=body.copy()
    hands={}
    for i,side in enumerate(SIDES):
        raw_xy=all_points[:,order+(21 if i==0 else 0)]
        distance=np.linalg.norm(raw_xy-raw_xy[:,:1],axis=2)
        inside=((raw_xy>=0)&(raw_xy<872)).all(-1)
        used=(inside&(distance<3.2*np.median(distance[:,w.ROOTS],axis=1)[:,None]))[:,w.FINGER_JOINTS]
        obs=np.stack([xy*ad['scale']+ad['offset'] for xy,ad in zip(raw_xy,adapters)])
        candidate,hands[side]=w.prior.choose_hand(key,i,layer,pack,means,rest,world,project,obs,used)
        if candidate is not None:
            final[19+i]=candidate[19+i]
            finger=slice(23+15*i,38+15*i)
            final[finger]=candidate[finger]
    _,before=w.old.mesh(layer,body,pack)
    vertices,joints=w.old.mesh(layer,final,pack)
    assert np.max(np.abs(joints[:22]-before[:22]))<1e-6
    file=OUT/'poses'/f'{key}_dv5.npz'
    with file.open('xb') as f:
        np.savez_compressed(f,**dict(pack,locked=final))
    write(OUT/'poses'/f'{key}_dv5.json',dict(sha256=sha(file),v3=original['name'],v4=winner,
          v3_candidates=probes,v4_candidates=new_probes,hands=hands,outline_steps=frame.logs[0]['steps'],
          faces=len(model.face),exit_status=0))
    print(key,winner,{k:h['source'] for k,h in hands.items()},flush=True)

if __name__=='__main__':
    main(int(sys.argv[1]))
