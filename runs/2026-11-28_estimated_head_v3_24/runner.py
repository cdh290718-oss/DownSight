import sys
from pathlib import Path
import numpy as np
import torch
import cv2

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT/'outputs/estimated_head_v3_24_20261128'
sys.path.insert(0,str(ROOT/'runs/2026-11-28_v3_shoulder_anchor24'))
from anchor24 import prev, read, sha, SAMPLE
from importlib.util import spec_from_file_location, module_from_spec
spec=spec_from_file_location('head_measure',ROOT/'runs/2026-11-28_joint_to_head24/measure.py')
head_measure=module_from_spec(spec)
spec.loader.exec_module(head_measure)
stereo_joint=head_measure.stereo_joint
sys.path.insert(0,str(ROOT/'runs/2026-11-23_fullbody_joint_candidates'))
import search
import candidates as wrist
write=prev.write
MODES=('official_left','official_right','stereo_left','stereo_right')
prev.base.fit.camera_files=prev.ref.camera_files

def prepare():
    model,cam=prev.ref.common.setup_model()
    rest=(model.layer['neutral'].J_regressor @ model.layer['neutral'].v_template).detach().numpy()
    cameras=[cam(p) for p in prev.ref.camera_files()]
    subset=read(SAMPLE)['rows']
    prepared=[]
    source={}
    for split,folder,condition,truthpath in [
        ('test',prev.base.OUT,'rw20000',prev.ref.SOURCE/'reference.json'),
        ('validation',prev.VAL,'baseline',prev.OUT/'validation_truth.json')]:
        receipt=read(search.RUN/f'evidence/{split}_search.json')
        assert sha(folder/'prepared.json')==receipt['prepared_sha256']
        scores=read(search.RUN/f'evidence/{split}_results.json')
        assert sha(truthpath)==scores['truth_sha256']
        rows={r['pair']:r for r in read(folder/'prepared.json')['items'] if r['condition']==condition}
        truth=read(truthpath)
        cfg=read(folder/'protocol.json')
        source[split]=dict(prepared=sha(folder/'prepared.json'),truth=sha(truthpath))
        for sample in subset:
            if sample['split']!=split:continue
            pair=sample['pair']
            original=rows[pair]
            orientation=np.asarray(original['initial_body_rotation'])
            for mode in MODES:
                side=mode.split('_')[1]
                name=('L' if side=='left' else 'R')+'_Shoulder'
                native=16 if side=='left' else 17
                if mode.startswith('official'):
                    idx=prev.ref.common.NATIVE_IDS.index(native)
                    point=np.array(truth[pair]['gt'][idx])
                else:
                    point=stereo_joint(original,name,cameras)
                head=point+orientation@(rest[15]-rest[native])
                row={k:original[k] for k in ('pair','points','inputs','initial_body_rotation')}
                row.update(condition='baseline' if mode==MODES[0] else mode, mode=mode, head_position=head.tolist())
                prepared.append(row)
    assert len(prepared)==96
    write(OUT/'prepared.json',dict(items=prepared))
    write(OUT/'protocol.json',cfg)
    write(RUN/'evidence/inputs.json',dict(prepared_sha256=sha(OUT/'prepared.json'),protocol_sha256=sha(OUT/'protocol.json'),
        sample_sha256=sha(SAMPLE),sources=source, modes=MODES))
def fit():
    prev.base.fit.RUN=prev.base.fit.OUT=OUT
    prev.base.fit.Problem=prev.base.trial.TorsoOnly
    sys.argv=[__file__,'--threads','1']
    prev.base.fit.main()
def select():
    model,cam=prev.ref.common.setup_model()
    adapters=[read(p)['input_adapter'] for p in prev.ref.camera_files()]
    cfg=read(OUT/'protocol.json');rows=read(OUT/'prepared.json')['items']
    fitinfo=read(OUT/'fit_complete.json');pack=dict(np.load(OUT/'budget_20000.npz'))
    samples={r['pair']:r for r in read(SAMPLE)['rows']}
    selected=[];results=[]
    with torch.no_grad():
        for i,row in enumerate(rows):
            pair=row['pair']; item=dict(pair=pair,mode=row['mode'],step=int(pack['selected_step'][i]))
            results.append(item)
            if item['step']<0:
                item['status']='no_feasible_checkpoint';continue
            folder=ROOT/'outputs/fixed_floor24_20261123/gallery'/pair
            paths=[folder/f'{v}.png' for v in ('left','right')]
            assert [sha(p) for p in paths]==samples[pair]['image_sha256']
            arms=wrist.frame_candidates(row,pack,i,model,cam,[cv2.imread(str(p)) for p in paths],adapters,cfg)
            base={f:pack[f][i] for f in search.FIELDS}
            w={k:v.copy() for k,v in base.items()}
            for (s,e,_),opts in zip(wrist.ARMS,arms):
                w['body_pose'][[s-1,e-1]]=min(opts,key=lambda x:x['loss'])['pose']
            options,probes=search.frame(row,w,base,model,cam,cfg)
            assert abs(options[0]['loss']-pack['loss'][i])<2e-6
            best=min(options,key=lambda o:o['loss'])
            item.update(status='ok',index=len(selected),choice=best['name'],loss=best['loss'],probes=probes)
            selected.append({k:best.get(k,base[k]) for k in search.FIELDS})
    with (OUT/'selected.npz').open('xb') as stream:
        np.savez_compressed(stream,**{k:np.stack([x[k] for x in selected]) for k in search.FIELDS})
    write(RUN/'evidence/selection.json',dict(rows=results,selected_sha256=sha(OUT/'selected.npz'),
        fit_sha256=sha(OUT/'budget_20000.npz'),exit_status=0))
if __name__=='__main__':
    torch.set_num_threads(1);cv2.setNumThreads(1)
    {'prepare':prepare,'fit':fit,'select':select}[sys.argv[1]]()
