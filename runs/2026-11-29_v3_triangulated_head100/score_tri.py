"""Evaluate only selected poses against the official Head and body joints."""
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location

import numpy as np
import torch

from tri_body import MODES, OUT, ROOT, RUN, SHARDS, TRUTH, prev, previous, read, sha, write

spec = spec_from_file_location('midshoulder_metrics',previous.RUN/'evaluate.py')
metrics = module_from_spec(spec)
spec.loader.exec_module(metrics)


def main():
    torch.set_num_threads(1)
    receipt = read(RUN/'evidence/inputs.json')
    assert sha(TRUTH)==receipt['truth']
    truth = read(TRUTH)
    archive_path = prev.base.OUT/'prepared.json'
    assert sha(archive_path)==read(previous.RUN/'evidence/inputs.json')['archive_prepared']
    heads = {r['pair']:np.array(r['head_position']) for r in read(archive_path)['items']
             if r['condition']=='rw20000'}
    baseline_path = ROOT/'runs/2026-11-29_v3_fullbody_head100/evidence/results.json'
    baseline = {r['pair']:r['scores'] for r in read(baseline_path)['rows']}
    model,_ = prev.ref.common.setup_model()
    layer = model.layer['neutral']
    rest = (layer.J_regressor @ layer.v_template).detach().numpy()
    shoulder_to_head = rest[15] - rest[[16,17]].mean(0)
    obs = prev.ref.common.OBS
    native = np.array(prev.ref.common.NATIVE_IDS)[obs]
    rows = {pair:dict(pair=pair,subject=data['subject'],scores={}) for pair,data in sorted(truth.items())}
    failures, execution = [], []
    for index in range(SHARDS):
        folder = OUT/str(index)
        selection = read(folder/'selection.json')
        assert selection['exit_status']==0
        fit = read(folder/'fit_complete.json')
        assert fit['exit_status']==0 and fit['steps']==20000
        for name, digest in receipt['shards'][index].items():
            assert sha(folder/f'{name}.json')==digest
        assert sha(folder/'selected.npz')==selection['selected_sha256']
        prepared = {(r['pair'],r['mode']):r for r in read(folder/'prepared.json')['items']}
        execution.append(dict(shard=index,rows=len(selection['rows']),fit_sha256=sha(folder/'budget_20000.npz'),
                              selected_sha256=selection['selected_sha256'],
                              selection_sha256=sha(folder/'selection.json'),exit_status=0))
        with np.load(folder/'selected.npz') as archive:
            pack = dict(archive)
        for record in selection['rows']:
            pair,mode = record['pair'],record['mode']
            if record['status']!='ok':
                failures.append(record)
                continue
            full = prev.ref.full_joints(pack,layer,record['index'])
            target = np.array(truth[pair]['gt'])[obs]
            result = metrics.pose_score(full,heads[pair],target,native)
            supplied = np.array(prepared[pair,mode]['head_position'])
            result['input_head_mm'] = float(1000*np.linalg.norm(supplied-heads[pair]))
            assert abs(result['input_head_mm']-baseline[pair]['stereo_mid']['input_head_mm'])<1e-6
            result['n_3d'] = sum(pt['used_3d'] for pt in prepared[pair,mode]['points'])
            rows[pair]['scores'][mode] = result
    matched = [r for r in rows.values() if all(m in r['scores'] for m in MODES)]
    summary = {}
    for mode in MODES:
        values = [r['scores'][mode] for r in matched]
        summary[mode] = dict(metrics.summarize(values),
            head_p90_mm=float(np.percentile([r['head_mm'] for r in values],90)),
            better_than_midpoint_count=sum(r['scores'][mode]['head_mm'] <
                                            baseline[r['pair']]['stereo_mid']['input_head_mm'] for r in matched))
    controls = {}
    for mode, column in [('stereo_mid','input_head_mm'),('body_only_auto_all','head_mm'),('body_only_official_all','head_mm')]:
        values = [baseline[r['pair']][mode][column] for r in matched]
        controls[mode] = dict(n=len(values), head_mm=float(np.mean(values)),head_p90_mm=float(np.percentile(values,90)))
    points = read(RUN/'evidence/point_coverage.json')['points']
    assert len(points)==1200 and len({(r['pair'],r['joint']) for r in points})==1200
    names = [prev.ref.common.NAMES[i] for i in obs]
    by_joint = {n:{m:sum(p[k] for p in points if p['joint']==n) for m,k in zip(MODES,('raw','weighted'))} for n in names}
    write(RUN/'evidence/results.json',dict(rows=list(rows.values()),summary=summary,controls=controls,
          joint_order=names,point_counts_by_joint=by_joint,point_counts={m:sum(r[m] for r in by_joint.values()) for m in MODES},
          geometry_reasons=dict(Counter(p['geometric_status'] for p in points)),
          standard_shoulder_to_head_mm=(1000*shoulder_to_head).tolist(),
          failures=failures,execution=execution,baseline_sha256=sha(baseline_path),exit_status=0))
    for key,stat in {**summary,**controls}.items():
        print(key,stat['n'],round(stat['head_mm'],2),round(stat['head_p90_mm'],2))


if __name__=='__main__':
    main()
