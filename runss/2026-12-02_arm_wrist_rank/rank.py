"""Rank the previous feasible poses by local wrist rotation and recheck the full mesh."""
import sys
from pathlib import Path
from egosmplx_pipeline.golden_d_views import render_floor_views
RUN=Path(__file__).resolve().parent
BASE=RUN.parent/'2026-12-02_arm_no_fold_gate'
sys.path.insert(0,str(BASE))
import replay as old
from replay import (ROOT, CLIP, GROUP, OUT, SIDES, ref, early, inputs, read, write, sha, full_counts, mat,
                    cone, proj, torch, np, cv2)

DEST=ROOT/'outputs/arm_wrist_rank'/CLIP

def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model,_=early.src.v3.ref.common.setup_model()
    src=early.src
    src.OUT=OUT
    layer=model.layer['neutral'].eval()
    faces=np.asarray(model.face,np.int32)
    rest=(layer.J_regressor@layer.v_template).numpy().astype(float)
    parts=proj.groups(layer,faces)
    labels=np.zeros(len(faces),np.uint8)
    for i,part in enumerate(('head','L_hand','R_hand'),1):
        labels[parts==part]=i
    means=layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral=np.zeros((53,3),np.float32)
    neutral[23:]=-means
    _,rh=src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    cases,_=inputs()
    base=read(BASE/'evidence'/f'video{CLIP}.json')
    cfg=read(GROUP/'evidence/results.json')
    assert sha(OUT/'checkpoints.npz')==cfg['early_fit']['parameters_sha256']
    saved=dict(np.load(OUT/'checkpoints.npz'))
    samples=read(GROUP/'evidence/hands.json')['samples']
    proj.RUN=RUN
    grids={}
    report={}
    for index,(key,c) in enumerate(cases.items()):
        record=base['cases'][key]['hinge']
        path=old.DEST/(key+'_forearm.json')
        assert sha(path)==record['sha256']
        d=read(path)
        original,pack=c['body'],c['pack']
        receipts=early.gate.receipts_for_attachment(key,samples[key])
        sides=[s for s in SIDES if samples[key][s]['status']=='WiLoR']
        def attach(pose):
            world=ref.prior.fk(pose,pack,rest,layer.parents.numpy())[1]
            return src.attach(pose,layer,means,rh,c['views'],receipts,key,world)[0]
        def pose_for(n):
            if n is None:
                return attach(original)
            t=d['trials'][n]
            mode,start,step=t['start'].split('_')
            offset=(early.MODES.index(mode)*len(early.SEEDS)+int(start))*len(cases)
            body=original.copy()
            body[:23]=saved[step][offset+index]
            for j,s in enumerate(SIDES):
                frame=old.selector.elbow_model.Elbow(rest,j)
                angles=frame.decompose(mat(body[17+j]))
                target=t['target_twist']
                angles[2]=d['base']['elbow'][s]['twist_deg'] if target=='original' else target
                body[17+j]=old.selector.rv(frame.compose(angles))
            return attach(body)
        previous=d['selected']
        assert previous==record['after']['index']
        p0=pose_for(previous)
        v0,_=src.mesh(layer,p0,pack)
        assert full_counts(v0,faces,parts)==record['after']['full']
        w0=ref.prior.fk(p0,pack,rest,layer.parents.numpy())[1]
        ranked=[]
        for n,t in enumerate(d['trials']):
            if t['passes']:
                wrist=[t['hand']['sides'][s]['wrist_local_deg'] for s in sides]
                ranked.append((float(np.mean(wrist)) if wrist else 0.,old.score(t),n))
        checks=[]
        choice=None
        for wrist,score,n in sorted(ranked):
            pose=pose_for(n)
            verts,_=src.mesh(layer,pose,pack)
            full=full_counts(verts,faces,parts)
            accepted=all(full[k]<=d['whole_mesh_base'][k] for k in ('total','hand_internal','hand_external'))
            checks.append(dict(index=n,mean_wrist=wrist,whole_mesh=full,passed=accepted))
            if accepted:
                choice=n
                break
        if choice is None:
            assert previous is None
            pose,verts,full=p0,v0,d['whole_mesh_base']
        w1=ref.prior.fk(pose,pack,rest,layer.parents.numpy())[1]
        palm={s:ref.prior.angle(w1[20+j]@w0[20+j].T) for j,s in enumerate(SIDES) if s in sides}
        assert all(v<.001 for v in palm.values())
        m=d['hand_base'] if choice is None else d['trials'][choice]['hand']
        for j,s in enumerate(SIDES):
            assert abs(np.rad2deg(np.linalg.norm(pose[19+j]))-m['sides'][s]['wrist_local_deg'])<1e-4
        row=dict(previous=previous,choice=choice,matched=sides,palm_delta_deg=palm,local_candidates=len(ranked),
                 checks=checks,before=record['after'],after=dict(metrics=m,full=full))
        root = mat(original[21]) @ mat(pack['global0'])
        if previous!=choice:
            path=DEST/(key+'_final.obj')
            cone.KEY=key
            if not path.exists():
                cone.save_obj(path,verts,faces)
            v1,f=src.load_obj(path)
            assert np.array_equal(faces,f) and np.max(abs(v1-verts))<1e-8
            row['obj_sha256']=sha(path)
            imgs=[cv2.imread(str(OUT/'images'/f'{key}_{s}.png')) for s in SIDES]
            row['render']=cone.base.render(key,{'Previous':v0,'Wrist rank':v1},faces,
                   root,labels,c['views'],imgs,list(map(read,ref.cameras())),grids,full_view=render_floor_views)
        else:
            assert np.array_equal(verts,v0)
            row['full_render'] = proj.save(key+'_obj', render_floor_views({'v8h': verts}, faces, root))
        report[key]=row
        print(key,previous,choice,flush=True)
    write(RUN/'evidence'/f'video{CLIP}.json',dict(cases=report,input_sha256=sha(BASE/'evidence'/f'video{CLIP}.json'),exit_status=0))

if __name__=='__main__':
    main()
