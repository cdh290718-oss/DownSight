"""Score archived and estimated-Head v3 poses against the same 100 reference frames."""
import numpy as np
import torch

from midshoulder import (OUT, RUN, MODES, SHARDS, TRUTH, checked_folder, prev, read,
                         search, sha, write)


def pose_score(full, head, truth, native):
    pred = full[native]
    joint_errors = 1000 * np.linalg.norm(pred-truth, axis=1)
    pa_error = 1000 * np.linalg.norm(prev.align(pred, truth)-truth, axis=1).mean()
    return dict(pa_mm=float(pa_error), nonpa_mm=float(joint_errors.mean()),
                head_mm=float(1000*np.linalg.norm(full[15]-head)),
                joint_errors_mm=joint_errors.tolist())


def summarize(scores):
    joints = np.array([s['joint_errors_mm'] for s in scores])
    return dict(n=len(scores),
                **{k:float(np.mean([s[k] for s in scores])) for k in ('pa_mm','nonpa_mm','head_mm')},
                rmse_mm=float(np.sqrt(np.mean(joints**2))),
                input_head_mm=float(np.mean([s['input_head_mm'] for s in scores])),
                input_head_p90_mm=float(np.percentile([s['input_head_mm'] for s in scores],90)),
                joint_rmse_mm=np.sqrt(np.mean(joints**2,axis=0)).tolist())


def main():
    torch.set_num_threads(1)
    sealed, checkpoints, estimates, coverage = {}, {}, {}, []
    for i in range(SHARDS):
        folder = checked_folder(i)
        selection = read(folder/'selection.json')
        path = folder/'selected.npz'
        assert selection['exit_status'] == 0 and sha(path) == selection['selected_sha256']
        with np.load(path) as archive:
            fit = dict(archive)
        prepared = read(folder/'prepared.json')['items']
        for record, row in zip(selection['rows'], prepared):
            key = (row['pair'], row['mode'])
            assert key == (record['pair'],record['mode']) and key not in checkpoints
            checkpoints[key] = record
            estimates[key] = np.asarray(row['head_position'])
            if record['status'] == 'ok':
                sealed[key] = (fit, record['index'])
        coverage.append(dict(shard=i, selected_sha256=sha(path), fit_sha256=sha(folder/'budget_20000.npz'),
                             selection_sha256=sha(folder/'selection.json'), status=selection['exit_status']))
    assert len(checkpoints)==400
    primary_failures = [record for record in checkpoints.values() if record['status']!='ok']
    recovered = []
    if primary_failures:
        folder = OUT/'positive_start'
        retry = read(RUN/'evidence/retry.json')
        assert retry['exit_status']==0
        for name in ('prepared','protocol','selection'):
            assert sha(folder/f'{name}.json')==retry[f'{name}_sha256']
        selection = read(folder/'selection.json')
        path = folder/'selected.npz'
        assert sha(path)==selection['selected_sha256']
        with np.load(path) as archive:
            fit = dict(archive)
        for record in selection['rows']:
            key = (record['pair'], record['mode'])
            if key not in sealed and record['status']=='ok':
                sealed[key] = (fit, record['index'])
                recovered.append(record)
        coverage.append(dict(shard='positive_start', selected_sha256=sha(path),
                             fit_sha256=sha(folder/'budget_20000.npz'),
                             selection_sha256=sha(folder/'selection.json'), status=selection['exit_status']))
    receipt = read(RUN/'evidence/inputs.json')
    assert sha(TRUTH) == receipt['truth']
    truth = read(TRUTH)
    baseline = read(search.RUN/'evidence/test_results.json')
    archive = read(search.RUN/'evidence/test_search.json')
    choicepath = search.OUT/'test_choices.json'
    bankpath = search.OUT/'test_bank.npz'
    assert sha(choicepath)==archive['choices_sha256'] and sha(bankpath)==archive['parameter_sha256']
    options = read(choicepath)
    with np.load(bankpath) as saved:
        bank = dict(saved)
    assert sha(prev.base.OUT/'prepared.json')==receipt['archive_prepared']
    input_heads = {r['pair']:np.asarray(r['head_position']) for r in read(prev.base.OUT/'prepared.json')['items']
                   if r['condition']=='rw20000'}
    model,_ = prev.ref.common.setup_model()
    layer = model.layer['neutral']
    obs = prev.ref.common.OBS
    native = np.asarray(prev.ref.common.NATIVE_IDS)[obs]
    rows = []
    for pair, data in sorted(truth.items()):
        gt = np.asarray(data['gt'])[obs]
        head = input_heads[pair]
        opt = options[pair]
        full = prev.ref.full_joints(bank, layer, opt['offset']+opt['best'])
        original = pose_score(full, head, gt, native)
        published = baseline['rows'][pair]['scores']['joint']
        assert abs(original['nonpa_mm']-published['mpjpe'])<.001
        assert abs(original['pa_mm']-published['pa'])<.001
        scores = {'official_head':dict(original,input_head_mm=0.)}
        for mode in MODES:
            key = (pair,mode)
            if key not in sealed:
                continue
            pack, index = sealed[key]
            input_head = estimates[key]
            full = prev.ref.full_joints(pack, layer, index)
            scores[mode] = dict(pose_score(full, head, gt, native),
                                input_head_mm=float(1000*np.linalg.norm(input_head-head)))
        vectors = {mode: estimates[pair,mode]-head for mode in MODES}
        rows.append(dict(pair=pair,subject=data['subject'],scores=scores,
                        input_head_errors_mm={mode:float(1000*np.linalg.norm(vector)) for mode,vector in vectors.items()},
                        midpoint_triangulation_error_mm=float(1000*np.linalg.norm(vectors['stereo_mid']-vectors['official_mid']))))
    assert len(rows)==100
    methods = ('official_head',*MODES)
    matched = [r for r in rows if all(m in r['scores'] for m in methods)]
    summary = {m:summarize([r['scores'][m] for r in matched]) for m in methods}
    comparisons = {}
    for mode, ref in [('official_mid','official_right'),('stereo_mid','stereo_right'),('stereo_mid','official_head')]:
        comparisons[f'{mode}_vs_{ref}'] = {
            k:dict(better=sum(r['scores'][mode][k]<r['scores'][ref][k] for r in matched),
                   mean_change_mm=float(np.mean([r['scores'][mode][k]-r['scores'][ref][k] for r in matched])))
            for k in ('input_head_mm','head_mm','pa_mm','nonpa_mm')}
    write(RUN/'evidence/results.json', dict(rows=rows, matched=summary, comparisons=comparisons,
          head_inputs={mode:dict(n=len(rows),mean_mm=float(np.mean([r['input_head_errors_mm'][mode] for r in rows])),
                                 p90_mm=float(np.percentile([r['input_head_errors_mm'][mode] for r in rows],90)))
                       for mode in MODES},
          primary_matched={m:summarize([r['scores'][m] for r in matched
                                        if r['pair'] not in {f['pair'] for f in primary_failures}])
                           for m in methods},
          midpoint_triangulation_mean_mm=float(np.mean([r['midpoint_triangulation_error_mm'] for r in rows])),
          joint_order=[prev.ref.common.NAMES[i] for i in obs],
          primary_failures=primary_failures, recovered=recovered,
          failures=[r for key,r in checkpoints.items() if key not in sealed],
          coverage=coverage, archive_choices_sha256=sha(choicepath), archive_parameters_sha256=sha(bankpath),
          exit_status=0))
    for mode, result in summary.items():
        print(mode, {k:round(v,3) for k,v in result.items() if k!='joint_rmse_mm'})


if __name__ == '__main__':
    main()
