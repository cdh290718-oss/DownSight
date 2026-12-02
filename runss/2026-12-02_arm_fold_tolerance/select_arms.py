"""Replay the two published groups with identical body checkpoints and WiLoR receipts."""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

RUN=Path(__file__).resolve().parent
CLIP=sys.argv[1]
assert CLIP in ('003','004')
GROUP=RUN.parent/f'2026-12-02_video{CLIP}_new_arms'
COMMON=RUN.parent/'2026-12-02_video004_new_arms'
sys.path[1:1]=[str(GROUP),str(COMMON)]
from paths_local import OUT, ROOT, SIDES, cameras, read, sha, write
from arm_job import early, inputs, prior, proj, cone, aggregate
from fit_arms import full_counts, mat
import selector

DEST=ROOT/'outputs/arm_fold_tolerance'/CLIP
early.CLIP=CLIP

def same_trials(before,after):
    assert before['base']==after['base'] and before['hand_base']==after['hand_base']
    assert before['whole_mesh_base']==after['whole_mesh_base']
    assert len(before['trials'])==len(after['trials'])
    for a,b in zip(before['trials'],after['trials']):
        for k in ('start','target_twist','body','hand'):
            assert a[k]==b[k],k
        assert not (a['passes'] and not b['passes'])

def item(record):
    idx=record['selected']
    if idx is None:
        return dict(index=None,metrics=record['hand_base'],full=record['whole_mesh_base'])
    t=record['trials'][idx]
    return dict(index=idx,start=t['start'],twist=t['target_twist'],metrics=t['hand'],full=t['whole_mesh'])

def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cases,_=inputs()
    old_summary=read(GROUP/'evidence/results.json')
    old_execution=read(GROUP/'evidence/execution.json')
    archived=old_execution.get('private_trial_receipts',old_execution.get('artifacts'))
    assert sha(OUT/'checkpoints.npz')==old_summary['early_fit']['parameters_sha256']
    model,_=early.src.v3.ref.common.setup_model()
    layer=model.layer['neutral'].eval()
    faces=np.asarray(model.face,np.int32)
    parts=proj.groups(layer,faces)
    labels=np.zeros(len(faces),np.uint8)
    for i,part in enumerate(('head','L_hand','R_hand'),1):
        labels[parts==part]=i
    proj.RUN=RUN
    grids={}
    results={}
    for i,(key,c) in enumerate(cases.items()):
        row={}
        for mode,suffix in [('hinge',''),('control','_control')]:
            name=key+suffix+'_forearm.json'
            assert sha(OUT/name)==archived[name]
            selector.select(i,DEST,mode)
            before,after=read(OUT/name),read(DEST/name)
            same_trials(before,after)
            old,new=item(before),item(after)
            assert old['index']==old_summary['cases'][key][mode]['selected']
            info=dict(old=old,new=new,passes_before=sum(t['passes'] for t in before['trials']),
                      passes_after=sum(t['passes'] for t in after['trials']),trial_sha256=sha(DEST/name))
            if key=='v003_new03' and mode=='hinge':
                prior_example=read(GROUP/'evidence/rejected_example.json')
                n=prior_example['trial_index']
                t=after['trials'][n]
                assert t['hand']==prior_example['candidate']
                info['previous_example']=dict(index=n,locally_eligible=t['passes'],whole_mesh=prior_example['whole_mesh'],
                    final_selected=new['index']==n,metrics=t['hand'])
            row[mode]=info
            if mode=='control':
                continue
            path=OUT/'export'/(key+'_final.obj')
            assert sha(path)==old_summary['cases'][key]['obj_sha256']
            old_v,f=early.src.load_obj(path)
            assert np.array_equal(faces,f) and full_counts(old_v,faces,parts)==old['full']
            if new['index']==old['index']:
                if new['index'] is not None:
                    assert np.array_equal(np.load(DEST/(key+'_selected_hand.npy')),np.load(OUT/(key+'_selected_hand.npy')))
                info['obj_sha256']=sha(path)
                continue
            assert new['index'] is not None
            pose=np.load(DEST/(key+'_selected_hand.npy'))
            verts,joints=early.src.mesh(layer,pose,c['pack'])
            assert full_counts(verts,faces,parts)==new['full']
            path=DEST/(key+'_final.obj')
            cone.KEY=key
            if not path.exists():
                cone.save_obj(path,verts,faces)
            v,f=early.src.load_obj(path)
            assert np.array_equal(f,faces) and np.max(abs(verts-v))<1e-8
            info['obj_sha256']=sha(path)
            root=mat(c['body'][21])@mat(c['pack']['global0'])
            imgs=[cv2.imread(str(OUT/'images'/f'{key}_{s}.png')) for s in SIDES]
            info['render']=cone.base.render(key,{'Strict':old_v,'Relaxed':v},faces,root,labels,c['views'],
                                           imgs,list(map(read,cameras())),grids)
        row['stereo']=old_summary['cases'][key]['stereo_planes']
        results[key]=row
        print(key,'complete',flush=True)
    summaries={}
    for m in ('control','hinge'):
        summaries[m]={}
        for v in ('old','new'):
            rows=[c[m][v] for c in results.values()]
            s=aggregate([r['metrics'] for r in rows])
            s['whole_mesh_total']=sum(r['full']['total'] for r in rows)
            summaries[m][v]=s
    write(RUN/'evidence'/f'video{CLIP}.json',dict(cases=results,summary=summaries,
          sources=sha(GROUP/'evidence/results.json'),exit_status=0))

if __name__=='__main__':
    main()
