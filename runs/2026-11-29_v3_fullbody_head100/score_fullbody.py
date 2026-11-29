"""Score body-only Head estimates and standard v3 fits that reuse those estimates."""
from importlib.util import module_from_spec, spec_from_file_location

import numpy as np
import torch

from fullbody import MODES, RUN, SHARDS, TRUTH, get_folder, prev, previous, read, sha, write

spec = spec_from_file_location("midshoulder_metrics", previous.RUN/"evaluate.py")
metrics = module_from_spec(spec)
spec.loader.exec_module(metrics)
pose_score, summarize = metrics.pose_score, metrics.summarize

BASELINES = ('official_head', 'official_mid', 'stereo_mid')


def main():
    torch.set_num_threads(1)
    receipt = read(RUN/'evidence/inputs.json')
    assert sha(TRUTH)==receipt['truth']
    target = read(TRUTH)
    baseline_path = previous.RUN/'evidence/results.json'
    baseline = {r['pair']:r['scores'] for r in read(baseline_path)['rows']}
    heads = {r['pair']:np.array(r['head_position']) for r in read(prev.base.OUT/'prepared.json')['items']
             if r['condition']=='rw20000'}
    model,_ = prev.ref.common.setup_model()
    layer = model.layer['neutral']
    obs = prev.ref.common.OBS
    native = np.asarray(prev.ref.common.NATIVE_IDS)[obs]
    rows = {pair:dict(pair=pair,subject=rec['subject'],
                     scores={key:baseline[pair][key] for key in BASELINES})
            for pair,rec in sorted(target.items())}
    stages = ('body_only','reinject')
    coverage, failures = [], []
    violations = []
    point_counts = dict(auto_images=0, official_3d=0)
    for i in range(SHARDS):
        for stage in stages:
            folder = get_folder(i,stage)
            prepared_path = folder/'prepared.json'
            selection = read(folder/'selection.json')
            assert selection['exit_status']==0
            assert sha(folder/'selected.npz')==selection['selected_sha256']
            fit = read(folder/'fit_complete.json')
            assert fit['steps']==20000 and fit['exit_status']==0
            coverage.append(dict(shard=i,stage=stage,prepared_sha256=sha(prepared_path),
                                 selected_sha256=selection['selected_sha256'], fit_sha256=sha(folder/'budget_20000.npz'),
                                 selection_sha256=sha(folder/'selection.json'), fit_exit_status=fit['exit_status'],
                                 select_exit_status=selection['exit_status'], n=len(selection['rows'])))
            prepared = {(r['pair'],r['mode']):r for r in read(prepared_path)['items']}
            if stage == 'body_only':
                for row in prepared.values():
                    if row['mode'] == 'auto_all':
                        assert all('target_3d' not in p for p in row['points'])
                        point_counts['auto_images'] += sum(sum(p['valid']) for p in row['points'])
                    else:
                        assert all('target_3d' in p for p in row['points'])
                        point_counts['official_3d'] += len(row['points'])
            with np.load(folder/'selected.npz') as archive:
                pack = dict(archive)
            assert not pack['betas'].any()
            for selected in selection['rows']:
                pair,mode = selected['pair'],selected['mode']
                if selected['status']!='ok':
                    failures.append(dict(selected,stage=stage))
                    continue
                full = prev.ref.full_joints(pack,layer,selected['index'])
                gt = np.array(target[pair]['gt'])[obs]
                head = heads[pair]
                score = pose_score(full,head,gt,native)
                supplied_head = np.array(prepared[pair,mode]['head_position'])
                score['input_head_mm'] = float(1000*np.linalg.norm(supplied_head-head))
                if stage=='reinject':
                    assert abs(score['input_head_mm']-rows[pair]['scores']['body_only_'+mode]['head_mm'])<1e-5
                if stage=='body_only' and mode=='official_all':
                    seen = sum(any(p['valid']) for p in prepared[pair,mode]['points'])
                    if seen < 12:
                        violations.append(dict(pair=pair, points_with_2d_projection=seen, official_3d_points=12))
                rows[pair]['scores'][stage+'_'+mode] = score
    methods = (*BASELINES, *(stage+'_'+mode for stage in stages for mode in MODES))
    matched = [r for r in rows.values() if all(key in r['scores'] for key in methods)]
    assert len(rows)==100
    summary = {key:summarize([r['scores'][key] for r in matched]) for key in methods}
    comparisons = {}
    for stage in stages:
        for mode,base in [('auto_all','stereo_mid'),('official_all','official_mid')]:
            name = stage+'_'+mode
            comparisons[f'{name}_vs_{base}'] = {
                metric:dict(better=sum(r['scores'][name][metric]<r['scores'][base][metric] for r in matched),
                            mean_change_mm=float(np.mean([r['scores'][name][metric]-r['scores'][base][metric] for r in matched])))
                for metric in ('head_mm','pa_mm','nonpa_mm','input_head_mm')}
    write(RUN/'evidence/results.json',dict(rows=list(rows.values()),matched=summary,comparisons=comparisons,
          joint_order=[prev.ref.common.NAMES[i] for i in obs],failures=failures,coverage=coverage,
          official_3d_points_without_any_valid_projection=violations,baseline_sha256=sha(baseline_path),
          exit_status=0,first_stage_points=point_counts))
    for mode, data in summary.items():
        print(mode,{k:round(v,3) for k,v in data.items() if k!='joint_rmse_mm'})


if __name__=='__main__':
    main()
