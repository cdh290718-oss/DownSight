import sys
import numpy as np
import torch
from runner import RUN,OUT,ROOT,MODES,prev,read,sha,write

def main():
    torch.set_num_threads(1)
    selection=read(RUN/'evidence/selection.json')
    assert sha(OUT/'selected.npz')==selection['selected_sha256']
    pack=dict(np.load(OUT/'selected.npz'))
    choices={(r['pair'],r['mode']):r for r in selection['rows']}
    originals=read(ROOT/'runs/2026-11-28_v3_shoulder_anchor24/evidence/results.json')
    prepared={(r['pair'],r['mode']):r for r in read(OUT/'prepared.json')['items']}
    model,_=prev.ref.common.setup_model()
    ids=np.array(prev.ref.common.NATIVE_IDS)[prev.ref.common.OBS]
    output=[]
    for split,folder,condition,target_path in [('test',prev.base.OUT,'rw20000',prev.ref.SOURCE/'reference.json'),('validation',prev.VAL,'baseline',prev.OUT/'validation_truth.json')]:
        truth=read(target_path)
        heads={r['pair']:np.array(r['head_position']) for r in read(folder/'prepared.json')['items'] if r['condition']==condition}
        for orig in originals['rows']:
            if orig['split']!=split:continue
            pair=orig['pair'];target=np.asarray(truth[pair]['gt'])[prev.ref.common.OBS]
            scores={'official_head':orig['scores']['official_head']}
            for mode in MODES:
                choice=choices[pair,mode]
                if choice['status']!='ok':continue
                full=prev.ref.full_joints(pack,model.layer['neutral'],choice['index'])
                pred=full[ids];errors=1000*np.linalg.norm(pred-target,axis=1)
                expected=np.array(prepared[pair,mode]['head_position'])
                scores[mode]=dict(nonpa_mm=float(errors.mean()),pa_mm=float(1000*np.linalg.norm(prev.align(pred,target)-target,axis=1).mean()),head_mm=float(1000*np.linalg.norm(full[15]-heads[pair])),input_head_mm=float(1000*np.linalg.norm(expected-heads[pair])),joint_errors_mm=errors.tolist())
            output.append(dict(pair=pair,subject=orig['subject'],scores=scores))
    common=[r for r in output if len(r['scores'])==5]
    summary={}
    for m in ('official_head',*MODES):
        arr=[r['scores'][m] for r in common];e=np.array([x['joint_errors_mm'] for x in arr])
        summary[m]=dict(n=len(arr),pa_mm=float(np.mean([x['pa_mm'] for x in arr])),nonpa_mm=float(np.mean([x['nonpa_mm'] for x in arr])),rmse_mm=float(np.sqrt(np.mean(e**2))),head_mm=float(np.mean([x['head_mm'] for x in arr])))
    write(RUN/'evidence/results.json',dict(rows=output,matched=summary,failures=[r for r in selection['rows'] if r['status']!='ok'],exit_status=0))
    print(summary)
if __name__=='__main__':main()
