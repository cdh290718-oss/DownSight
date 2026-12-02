"""Replay the published selector with its fold-count veto disabled."""
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parent
PREVIOUS = RUN.parent/'2026-12-02_arm_fold_tolerance'
sys.path.insert(0,str(PREVIOUS))
import select_arms as ref
from select_arms import (CLIP, GROUP, OUT, ROOT, SIDES, early, inputs, read, write, sha, selector,
                         full_counts, mat, cone, proj, torch, np, cv2)

DEST = ROOT/'outputs/arm_no_fold_gate'/CLIP
BEFORE = ROOT/'outputs/arm_fold_tolerance'/CLIP


def skip_fold_count_veto(candidate, reference):
    return True


def score(t):
    a,b = t['body'],t['hand']
    return a['sharp']+b['sharp']+.3*((a['plane'] or 0)+(b['plane'] or 0))


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    selector.folds_pass = skip_fold_count_veto
    cases,_ = inputs()
    results = read(PREVIOUS/'evidence'/f'video{CLIP}.json')
    checks = read(GROUP/'evidence/results.json')
    assert sha(OUT/'checkpoints.npz') == checks['early_fit']['parameters_sha256']
    model,_ = early.src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face,np.int32)
    parts = proj.groups(layer,faces)
    labels=np.zeros(len(faces),np.uint8)
    for i,part in enumerate(('head','L_hand','R_hand'),1):
        labels[parts==part]=i
    proj.RUN=RUN
    grids={}
    report={}
    for i,(key,case) in enumerate(cases.items()):
        row={}
        for mode,suffix in [('hinge',''),('control','_control')]:
            name=key+suffix+'_forearm.json'
            prev=results['cases'][key][mode]
            assert sha(BEFORE/name)==prev['trial_sha256']
            selector.select(i,DEST,mode)
            before,after=read(BEFORE/name),read(DEST/name)
            ref.same_trials(before,after)
            a,b=ref.item(before),ref.item(after)
            assert a==prev['new']
            item=dict(before=a,after=b,local_before=prev['passes_after'],
                      local_after=sum(t['passes'] for t in after['trials']),sha256=sha(DEST/name))
            row[mode]=item
            if key=='v003_new03' and mode=='hinge':
                k=prev['previous_example']['index']
                t=after['trials'][k]
                item['preferred']=dict(index=k,passes_local=t['passes'],score=score(t),selected=(b['index']==k))
                if b['index'] is not None:
                    item['selected_score']=score(after['trials'][b['index']])
            if mode!='hinge':
                continue
            base_obj=BEFORE/(key+'_final.obj')
            if not base_obj.exists():
                base_obj=OUT/'export'/(key+'_final.obj')
            assert sha(base_obj)==prev['obj_sha256']
            v0,f=early.src.load_obj(base_obj)
            assert np.array_equal(f,faces) and full_counts(v0,faces,parts)==a['full']
            if a['index']==b['index']:
                if b['index'] is not None:
                    assert np.array_equal(np.load(DEST/(key+'_selected_hand.npy')),np.load(BEFORE/(key+'_selected_hand.npy')))
                item['obj_sha256']=sha(base_obj)
                continue
            pose=np.load(DEST/(key+'_selected_hand.npy'))
            v1,_=early.src.mesh(layer,pose,case['pack'])
            assert full_counts(v1,faces,parts)==b['full']
            obj=DEST/(key+'_final.obj')
            cone.KEY=key
            if not obj.exists():
                cone.save_obj(obj,v1,faces)
            vertices,f=early.src.load_obj(obj)
            assert np.max(abs(vertices-v1))<1e-8 and np.array_equal(f,faces)
            item['obj_sha256']=sha(obj)
            photos=[cv2.imread(str(OUT/'images'/f'{key}_{s}.png')) for s in SIDES]
            item['render']=cone.base.render(key,{'Previous':v0,'No fold-count veto':vertices},
                faces,mat(case['body'][21])@mat(case['pack']['global0']),labels,case['views'],
                photos,list(map(read,ref.cameras())),grids)
        report[key]=row
        print(key,'complete',flush=True)
    write(RUN/'evidence'/f'video{CLIP}.json',dict(cases=report,baseline='d473b2a28568993df1763d7e7db08351adbb941c',
            previous_evidence_sha256=sha(PREVIOUS/'evidence'/f'video{CLIP}.json'),exit_status=0))


if __name__=='__main__':
    main()
