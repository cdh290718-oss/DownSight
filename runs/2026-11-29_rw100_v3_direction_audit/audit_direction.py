"""Score direction and flexion from the frozen v3 predicted and official 3D joints."""
from pathlib import Path
import sys

import numpy as np
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
PRIOR = RUN.parent/'2026-11-29_v3_midshoulder_head100'
sys.path.insert(0,str(PRIOR))
import midshoulder as source

TORSO = ('pelvis_lateral','torso_up','shoulder_lateral')
BONES = ('upper_arm','forearm','thigh','shank')
BENDS = ('elbow','knee')
CHAINS = (('upper_arm','forearm','elbow'),('thigh','shank','knee'))


def vectors(joints):
    ls, rs = joints['L_Shoulder'],joints['R_Shoulder']
    lh, rh = joints['L_Hip'],joints['R_Hip']
    out = dict(pelvis_lateral=lh-rh,torso_up=(ls+rs-lh-rh)/2,shoulder_lateral=ls-rs)
    for side in ('L','R'):
        for bone,start,end in [('upper_arm','Shoulder','Elbow'),('forearm','Elbow','Wrist'),
                               ('thigh','Hip','Knee'),('shank','Knee','Ankle')]:
            out[f'{side}_{bone}'] = joints[f'{side}_{end}']-joints[f'{side}_{start}']
    return out


def angle(a,b):
    assert min(np.linalg.norm(a),np.linalg.norm(b))>1e-6
    return float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a,b)),a@b)))


def stats(values):
    a = np.asarray(values)
    return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),
                p90=float(np.percentile(a,90)),over_30=int((a>30).sum()),
                over_60=int((a>60).sum()),max=float(a.max()))


def main():
    torch.set_num_threads(1)
    read, sha = source.read, source.sha
    receipt = read(PRIOR/'evidence/inputs.json')
    assert sha(source.TRUTH)==receipt['truth']
    gt = read(source.TRUTH)
    result_path = PRIOR/'evidence/results.json'
    previous = {r['pair']:r['scores']['stereo_mid'] for r in read(result_path)['rows']}
    prior_torso_path = RUN.parent/'2026-11-29_rw100_v3_torso_direction/evidence/results.json'
    prior_torso = {r['pair']:r['scores']['baseline']['angles_vs_official_deg']
                   for r in read(prior_torso_path)['rows']}
    model,_ = source.prev.ref.common.setup_model()
    layer = model.layer['neutral']
    common = source.prev.ref.common
    ids = np.asarray(common.NATIVE_IDS)[common.OBS]
    names = [common.NAMES[i] for i in common.OBS]
    rows, inputs = [], []
    for i in range(source.SHARDS):
        folder = source.checked_folder(i)
        file = folder/'selected.npz'
        selection = read(folder/'selection.json')
        assert selection['exit_status']==0 and sha(file)==selection['selected_sha256']
        inputs.append(dict(shard=i,parameters_sha256=sha(file),selection_sha256=sha(folder/'selection.json')))
        with np.load(file) as pack:
            assert not pack['betas'].any()
            for r in selection['rows']:
                if r['mode']!='stereo_mid':
                    continue
                assert r['status']=='ok'
                pair = r['pair']
                predicted = source.prev.ref.full_joints(pack,layer,r['index'])[ids]
                official = np.asarray(gt[pair]['gt'])[common.OBS]
                aligned = source.prev.align(predicted,official)
                point_error = 1000*np.linalg.norm(predicted-official,axis=1)
                assert abs(point_error.mean()-previous[pair]['nonpa_mm'])<.0001
                assert abs(1000*np.linalg.norm(aligned-official,axis=1).mean()-previous[pair]['pa_mm'])<.0001
                pred_v, gt_v, aligned_v = [vectors(dict(zip(names,a))) for a in (predicted,official,aligned)]
                errors = {k:angle(v,gt_v[k]) for k,v in pred_v.items()}
                pa_errors = {k:angle(v,gt_v[k]) for k,v in aligned_v.items()}
                assert np.allclose([errors[k] for k in TORSO],prior_torso[pair],atol=1e-6)
                bends = {}
                for side in ('L','R'):
                    for first,second,bend in CHAINS:
                        bends[f'{side}_{bend}'] = {
                            label:angle(vec[f'{side}_{first}'],vec[f'{side}_{second}'])
                            for label,vec in [('predicted',pred_v),('official',gt_v)]}
                rows.append(dict(pair=pair,subject=gt[pair]['subject'],angle_deg=errors,
                                 pa_angle_deg=pa_errors,bends_deg=bends,
                                 pa_mm=previous[pair]['pa_mm'],nonpa_mm=previous[pair]['nonpa_mm']))
    assert len(rows)==100 and len({r['pair'] for r in rows})==100
    keys = (*TORSO,*(f'{side}_{bone}' for bone in BONES for side in ('L','R')))
    summary = {k:{metric:stats([r[metric][k] for r in rows]) for metric in ('angle_deg','pa_angle_deg')}
               for k in keys}
    bend_summary = {}
    for joint in (f'{side}_{b}' for b in BENDS for side in ('L','R')):
        values = [r['bends_deg'][joint]['predicted'] - r['bends_deg'][joint]['official'] for r in rows]
        bend_summary[joint] = dict(stats(np.abs(values)),signed_mean=float(np.mean(values)))
    source.write(RUN/'evidence/results.json',dict(rows=sorted(rows,key=lambda r:r['pair']),directions=summary,
                 flexion=bend_summary,truth_sha256=receipt['truth'],baseline_sha256=sha(result_path),
                 prior_torso_sha256=sha(prior_torso_path),inputs=inputs,
                 command='bash runs/2026-11-29_rw100_v3_direction_audit/run.sh audit_direction',exit_status=0))


if __name__=='__main__':
    main()
