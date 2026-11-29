"""Export and verify the two sets of OBJ meshes with position-checked WiLoR hands."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import torch

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[1]
OUT=ROOT/'outputs/video34_dv3_wrist_gated_20261129'
PRIOR=RUN.parent/'2026-11-29_video003_midshoulder_native_wilor'
sys.path.insert(0,str(PRIOR))
import export_results as src
from export_results import SIDES, cameras, read, sha, write


def inputs():
    evidence=read(RUN/'evidence/inputs.json')
    assert [sha(p) for p in cameras()]==evidence['cameras']
    frame_poses={}
    receipts=[]
    for i,name in enumerate(('003','004')):
        folder=OUT/'fit'/str(i)
        assert sha(folder/'prepared.json')==evidence['shards'][str(i)]
        assert sha(folder/'protocol.json')==evidence['protocol_sha256']
        rows=read(folder/'prepared.json')['items']
        selection=read(folder/'selected.json')
        diag=read(folder/'diagnostic_20000.json')
        fit=read(folder/'fit_complete.json')
        assert fit['steps']==20000 and fit['exit_status']==0
        assert len(rows)==len(selection)==len(diag['ids'])==10
        assert all(diag['selected_feasible'])
        pose_file=folder/'selected.npz'
        with np.load(pose_file) as archive:
            params=dict(archive)
        for n,(row,sel) in enumerate(zip(rows,selection)):
            key=row['pair']
            assert key==sel['pair']==diag['ids'][n][0]==f'v{name}_{n+1:02d}'
            ix=sel['offset']+2
            assert not params['betas'][ix].any()
            body=np.vstack([params[k][ix].reshape(-1,3) for k in ('body_pose','delta','translation')]
                         +[np.zeros((30,3),dtype=params['body_pose'].dtype)])
            pack={s:params[s][ix] for s in ('betas','global0')}
            views=[np.array(row['inputs']['views'][e]['camera']['left_to_view']) for e in SIDES]
            frame_poses[key]=dict(row=row,body=body,pack=pack,views=views,
                converged=diag['convergence_pass'][n], chosen_body=sel['selected'][-1])
        receipts.append(dict(clip=name,selected_sha256=sha(pose_file),steps=fit['steps'],
                            feasible=sum(diag['selected_feasible']), strict_converged=sum(diag['convergence_pass'])))
    return frame_poses,receipts


def seed(layer, poses, receipts):
    seeds={}
    for key,case in poses.items():
        _,j=src.mesh(layer,case['body'],case['pack'])
        seeds[key]={eye:{side:{name:(j[n+i]@t[:3,:3].T+t[:3,3]).tolist()
                               for n,name in ((18,'elbow'),(20,'wrist'))} for i,side in enumerate(SIDES)}
                    for eye,t in zip(SIDES,case['views'])}
    path=OUT/'wrist_seeds.json'
    write(path,seeds)
    write(RUN/'evidence/wrists.json',dict(seeds_sha256=sha(path),fits=receipts,exit_status=0))


def receipts_for_attachment(key,samples):
    receipts={f'{key}_{e}':dict(hands={}) for e in SIDES}
    for side,r in samples.items():
        if r['status']=='WiLoR':
            receipts[f'{key}_{r["eye"]}']['hands'][side]=dict(sha256=r['sha256'],confidence=r['box']['confidence'])
    return receipts


def save_obj(key,v,f):
    path=OUT/'export'/f'{key}_cam3_m.obj'
    with path.open('x') as stream:
        stream.write(f'# {key}, D v3, wrist-matched native WiLoR, cam3 CV metres\n')
        np.savetxt(stream,v,fmt='v %.9f %.9f %.9f')
        np.savetxt(stream,f+1,fmt='f %d %d %d')
    vv,ff=src.load_obj(path)
    assert np.array_equal(ff,f) and np.max(np.abs(vv-v))<1e-8
    return path,vv,ff


def segment(clip,cases,overview):
    panel=np.vstack([np.hstack(overview[i:i+2]) for i in range(0,len(overview),2)])
    thumb=src.save_image('video'+clip+'_overview',panel)
    path=OUT/f'video{clip}_dv3_wrist_gated_OBJ.zip'
    with ZipFile(path,'x',ZIP_DEFLATED) as z:
        for row in cases:
            srcfile=OUT/'export'/row['obj']['name']
            z.write(srcfile,srcfile.name)
    with ZipFile(path) as z:
        assert len(z.namelist())==len(cases) and z.testzip() is None
        assert all(sha256(z.read(row['obj']['name'])).hexdigest()==row['obj']['sha256'] for row in cases)
    count=sum(r['observation_count'] for r in cases)
    return dict(overview=thumb,archive=path.name,archive_sha256=sha(path),pairs=len(cases),
        observation_count=count,rmse_px=float(np.sqrt(sum(r['sum_squared_px'] for r in cases)/count)),
        hands=Counter(h['status'] for r in cases for h in r['hands'].values()))


def render(model, layer, camera_models, poses, receipts):
    assert receipts==read(RUN/'evidence/wrists.json')['fits']
    samples=read(RUN/'evidence/hands.json')['samples']
    assert set(poses)==set(samples)
    src.RUN,src.OUT=RUN,OUT
    faces=np.asarray(model.face,np.int32)
    labels=layer.lbs_weights.argmax(1).numpy()
    means=layer.pose_mean.detach().numpy().reshape(-1,3)[25:]
    neutral=np.zeros((53,3),np.float32)
    neutral[23:]=-means
    _,rest=src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    ortho=src.mat([0.,np.pi/2,0.])
    records={}
    thumbs={'003':[],'004':[]}
    for key,c in poses.items():
        body,pack,views=c['body'],c['pack'],c['views']
        root=src.mat(body[21])@src.mat(pack['global0'])
        world=[root]
        for j in range(1,22):
            world.append(world[int(layer.parents[j])]@src.mat(body[j-1]))
        fitted,hands=src.attach(body,layer,means,rest,views,receipts_for_attachment(key,samples[key]),key,world)
        for i,side in enumerate(SIDES):
            if samples[key][side]['status']=='D v3':
                assert np.array_equal(body[19+i],fitted[19+i])
                assert np.array_equal(body[23+15*i:38+15*i],fitted[23+15*i:38+15*i])
        _,before=src.mesh(layer,body,pack)
        v,j=src.mesh(layer,fitted,pack)
        drift=float(np.max(np.linalg.norm(before[:22]-j[:22],axis=1))*1000)
        assert drift<.001
        obj,reloaded,topology=save_obj(key,v,faces)
        whole=src.render_pair(reloaded,topology,(root,root@ortho),(key+' Front',key+' Side'))
        img=src.save_image(key+'_obj',whole)
        thumbs[key[1:4]].append(cv2.resize(whole,None,fx=.68,fy=.68,interpolation=cv2.INTER_AREA))
        panels=[]
        for i,side in enumerate(SIDES):
            h=hands[side]
            hand_ids=np.r_[20+i,25+15*i:40+15*i]
            triangles=topology[np.isin(labels,hand_ids)[topology].sum(1)>=2]
            ids,new=np.unique(triangles,return_inverse=True)
            basis=src.palm_basis(j[src.HAND_JOINTS[i]])
            panels.append(src.render_pair(reloaded[ids],new.reshape(triangles.shape),
                (basis,basis@ortho),(key+' '+side+' '+h['source'],side+' profile')))
        hand_img=src.save_image(key+'_hands',np.vstack(panels))
        scoring=src.score(c['row'],j,before,camera_models,views)
        count=sum(e['count'] for e in scoring.values())
        squared=sum(e['sum_squared_px'] for e in scoring.values())
        records[key]=dict(obj=dict(name=obj.name,sha256=sha(obj),vertices=len(v),faces=len(faces)),
            rendered=dict(body=img,hands=hand_img),joint_drift_mm=drift,converged=c['converged'],
            chosen_body=c['chosen_body'],hands=samples[key], rmse_px=float(np.sqrt(squared/count)),
            observation_count=count,sum_squared_px=squared,views=scoring)
        print(key, records[key]['rmse_px'], {s:x['source'] for s,x in hands.items()},flush=True)
    summary={clip:segment(clip,[r for k,r in records.items() if k[1:4]==clip],panels)
             for clip,panels in thumbs.items()}
    write(RUN/'evidence/results.json',dict(cases=records,summary=summary,exit_status=0))


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    poses,receipts=inputs()
    model,Camera=src.v3.ref.common.setup_model()
    layer=model.layer['neutral'].eval()
    if sys.argv[1]=='seed':
        seed(layer,poses,receipts)
    else:
        assert sys.argv[1]=='render'
        render(model,layer,[Camera(p) for p in cameras()],poses,receipts)
