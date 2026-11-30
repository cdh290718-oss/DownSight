"""Retain WiLoR finger pose while reverting excessive wrist orientation changes."""
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import torch

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[1]
OUT=ROOT/'outputs/video34_wilor_wrist_angle_gate_20261130'
wr=RUN.parent/'2026-11-29_video004_wrist_geometry/audit.py'
spec=spec_from_file_location('wrist_audit',wr)
audit=module_from_spec(spec)
spec.loader.exec_module(audit)
gate,src=audit.gate,audit.src
read,sha,write=gate.read,gate.sha,gate.write
LIMIT_DEG=90.
DETAILS={('v004_07','left'),('v004_09','left'),('v004_09','right')}


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    poses,fits=gate.inputs()
    prior_dir=gate.RUN
    assert fits==read(prior_dir/'evidence/wrists.json')['fits']
    reference=read(prior_dir/'evidence/results.json')['cases']
    samples=read(prior_dir/'evidence/hands.json')['samples']
    model,C=src.v3.ref.common.setup_model()
    layer=model.layer['neutral'].eval()
    cams=[C(p) for p in gate.cameras()]
    faces=np.asarray(model.face,np.int32)
    weights=layer.lbs_weights.numpy()
    labels=weights.argmax(1)
    rest=layer.v_template.numpy().astype(float)
    joints=(layer.J_regressor@layer.v_template).numpy().astype(float)
    means=layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral=np.zeros((53,3),np.float32)
    neutral[23:]=-means
    _,j_ref=src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    src.RUN,src.OUT=RUN,gate.OUT
    audit.RUN=RUN
    ortho=src.mat([0.,np.pi/2,0.])
    cuts=[audit.section(rest,faces,joints[20+i],audit.unit(joints[20+i]-joints[18+i]),0) for i in range(2)]
    records={}
    thumbs={'003':[],'004':[]}
    for key,c in poses.items():
        body,pack,views=c['body'],c['pack'],c['views']
        root=src.mat(body[21])@src.mat(pack['global0'])
        world=[root]
        for i in range(1,22):
            world.append(world[int(layer.parents[i])]@src.mat(body[i-1]))
        wpose,assignment=src.attach(body,layer,means,j_ref,views,gate.receipts_for_attachment(key,samples[key]),key,world)
        selected=wpose.copy()
        hands={}
        for i,side in enumerate(src.SIDES):
            if samples[key][side]['status']=='D v3':
                hands[side]=dict(mode='D v3',change_deg=None,wrist_source='D v3',finger_source='D v3')
                continue
            relative=src.mat(wpose[19+i])@src.mat(body[19+i]).T
            deg=float(np.rad2deg(np.linalg.norm(src.rv(relative))))
            fallback=deg>LIMIT_DEG
            if fallback:
                selected[19+i]=body[19+i]
            hands[side]=dict(mode='fingers only' if fallback else 'full WiLoR',change_deg=deg,
                wrist_source='D v3' if fallback else assignment[side]['source'],
                finger_source=assignment[side]['source'])
        assert np.array_equal(selected[23:],wpose[23:])
        before,j_body=src.mesh(layer,body,pack)
        previous,j_previous=src.mesh(layer,wpose,pack)
        final,j_final=src.mesh(layer,selected,pack)
        source=gate.OUT/'export'/reference[key]['obj']['name']
        assert sha(source)==reference[key]['obj']['sha256']
        orig,src_faces=src.load_obj(source)
        assert np.array_equal(src_faces,faces) and np.max(np.abs(orig-previous))<1e-8
        drift=float(np.max(np.linalg.norm(j_final[:22]-j_previous[:22],axis=1))*1000)
        assert drift<.001
        obj=OUT/'export'/f'{key}_wrist_angle_gate_cam3_m.obj'
        with obj.open('x') as f:
            f.write(f'# {key}, D v3 body, WiLoR wrist angle gate {LIMIT_DEG:g} deg, cam3 CV metres\n')
            np.savetxt(f,final,fmt='v %.9f %.9f %.9f')
            np.savetxt(f,faces+1,fmt='f %d %d %d')
        v,f=src.load_obj(obj)
        assert np.array_equal(f,faces) and np.max(np.abs(v-final))<1e-8
        full=src.render_pair(v,f,(root,root@ortho),(key+' Front',key+' Side'))
        full_receipt=src.save_image(key+'_obj',full)
        thumbs[key[1:4]].append(cv2.resize(full,None,fx=.68,fy=.68,interpolation=cv2.INTER_AREA))
        hand_panels=[]
        for i,side in enumerate(src.SIDES):
            w=20+i
            stable=(labels==18+i)&(np.linalg.norm(rest-joints[w],axis=1)<.077)
            hand_support=np.isin(labels,[w,*range(25+15*i,40+15*i)])|stable
            ff=faces[hand_support[faces].all(1)]
            idx,inv=np.unique(ff,return_inverse=True)
            basis=src.palm_basis(j_final[src.HAND_JOINTS[i]])
            mode=hands[side]['mode']
            hand_panels.append(src.render_pair(v[idx],inv.reshape(ff.shape),(basis,basis@ortho),
                (f'{key} {side} | {mode}',side+' profile')))
            hands[side]['wrist_diameter_mm']={name:audit.metrics(audit.contour(m,cuts[i]))['equivalent_diameter_mm']
                for name,m in [('D v3',before),('previous',orig),('gated',v)]}
            if (key,side) in DETAILS:
                b0=src.palm_basis(j_body[src.HAND_JOINTS[i]])
                hands[side]['comparison_sha256']=audit.render(key,side,(orig,v),ff,
                    ('Original WiLoR wrist','Angle-gated wrist'),(b0,b0@ortho))
        hands_receipt=src.save_image(key+'_hands',np.vstack(hand_panels))
        views_score=src.score(c['row'],j_final,j_body,cams,views)
        count=sum(x['count'] for x in views_score.values())
        squared=sum(x['sum_squared_px'] for x in views_score.values())
        rmse=float(np.sqrt(squared/count))
        assert abs(rmse-reference[key]['rmse_px'])<1e-5
        records[key]=dict(hands=hands,original_obj_sha256=sha(source),body_joint_drift_mm=drift,
            rmse_px=rmse,n_2d=count,sum_squared_2d_px=squared,views=views_score,
            obj=dict(name=obj.name,sha256=sha(obj)),renders=dict(body=full_receipt,hands=hands_receipt))
        print(key,{s:(x['mode'],x['change_deg']) for s,x in hands.items()},flush=True)
    summary={}
    for clip,panels in thumbs.items():
        selected=[x for k,x in records.items() if k[1:4]==clip]
        modes=Counter(x['mode'] for r in selected for x in r['hands'].values())
        overall=src.save_image('video'+clip+'_overview',np.vstack([np.hstack(panels[i:i+2]) for i in range(0,10,2)]))
        archive=OUT/f'video{clip}_wrist_angle_gate_OBJ.zip'
        with ZipFile(archive,'x',ZIP_DEFLATED) as z:
            for r in selected:
                n=r['obj']['name']
                z.write(OUT/'export'/n,n)
        with ZipFile(archive) as z:
            assert z.testzip() is None and len(z.namelist())==10
            assert all(sha256(z.read(r['obj']['name'])).hexdigest()==r['obj']['sha256'] for r in selected)
        n_2d=sum(r['n_2d'] for r in selected)
        rmse=float(np.sqrt(sum(r['sum_squared_2d_px'] for r in selected)/n_2d))
        summary[clip]=dict(pairs=len(selected),hand_modes=modes,rmse_px=rmse,n_2d=n_2d,
            archive=archive.name,archive_sha256=sha(archive),overview=overall)
    write(RUN/'evidence/results.json',dict(threshold_deg=LIMIT_DEG,body_fits=fits,cases=records,
        summary=summary,exit_status=0))


if __name__=='__main__':
    main()
