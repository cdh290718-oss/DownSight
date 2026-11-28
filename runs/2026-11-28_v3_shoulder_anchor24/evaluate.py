"""Score sealed poses with official joint and Head targets in left-camera coordinates."""
import numpy as np
import torch
from anchor24 import MODES, OUT, RUN, SAMPLE, prev, read, sha, v3, write

METHODS = ('official_head', *MODES)


def summarize(rows):
    summary = {}
    for method in METHODS:
        scores = [r['scores'][method] for r in rows if method in r['scores']]
        if not scores:
            continue
        joints = np.array([s['joint_errors_mm'] for s in scores])
        frames = {k:float(np.mean([s[k] for s in scores])) for k in
                  ('nonpa_mm', 'pa_mm', 'head_mm', 'shoulder_mid_mm')}
        summary[method] = dict(**frames, rmse_mm=float(np.sqrt((joints**2).mean())), n=len(scores),
                               per_joint_rmse_mm=np.sqrt((joints**2).mean(0)).tolist())
    return summary


def main():
    torch.set_num_threads(1)
    selection = read(RUN/'evidence/selection.json')
    assert sha(OUT/'selected.npz') == selection['selected_sha256']
    pack = dict(np.load(OUT/'selected.npz'))
    choices = {(r['pair'],r['mode']):r for r in selection['rows']}
    prepared = {r['pair']:r for r in read(OUT/'prepared.json')['items']}
    model, _ = prev.ref.common.setup_model()
    layer = model.layer['neutral']
    obs = prev.ref.common.OBS
    native_ids = np.array(prev.ref.common.NATIVE_IDS)[obs]
    rows = []
    digests = {}
    for split, targets, folder, condition in [
            ('test', prev.ref.SOURCE/'reference.json', prev.base.OUT, 'rw20000'),
            ('validation', prev.OUT/'validation_truth.json', prev.VAL, 'baseline')]:
        receipt = read(v3.joint.RUN/f'evidence/{split}_search.json')
        refs = read(v3.joint.RUN/f'evidence/{split}_results.json')
        bankfile = v3.joint.OUT/f'{split}_bank.npz'
        records = v3.joint.OUT/f'{split}_choices.json'
        assert sha(targets) == refs['truth_sha256']
        assert sha(bankfile) == receipt['parameter_sha256']
        assert sha(records) == receipt['choices_sha256']
        assert sha(folder/'prepared.json') == receipt['prepared_sha256']
        truth = read(targets)
        heads = {r['pair']:np.array(r['head_position']) for r in read(folder/'prepared.json')['items']
                 if r['condition'] == condition}
        archive = dict(np.load(bankfile))
        archive_choices = read(records)
        digests[split] = dict(bank=sha(bankfile), choices=sha(records), truth=sha(targets))
        for sample in read(SAMPLE)['rows']:
            if sample['split'] != split:
                continue
            pair = sample['pair']
            target = np.array(truth[pair]['gt'])[obs]
            gt_mid = target[np.isin(native_ids, [16,17])].mean(0)
            center = np.array(prepared[pair]['shoulder_midpoint'])
            rec = archive_choices[pair]
            predictions = {'official_head':prev.ref.full_joints(archive, layer, rec['offset']+rec['best'])}
            for method in MODES:
                c = choices[pair,method]
                if c['status'] == 'ok':
                    predictions[method] = prev.ref.full_joints(pack, layer, c['index'])
            scores = {}
            for method, full in predictions.items():
                xyz = full[native_ids]
                errors = 1000*np.linalg.norm(xyz-target,axis=1)
                scores[method] = dict(nonpa_mm=float(errors.mean()),
                       pa_mm=float(1000*np.linalg.norm(prev.align(xyz,target)-target,axis=1).mean()),
                       head_mm=float(1000*np.linalg.norm(full[15]-heads[pair])),
                       shoulder_mid_mm=float(1000*np.linalg.norm(full[[16,17]].mean(0)-gt_mid)),
                       joint_errors_mm=errors.tolist())
            base = refs['rows'][pair]['scores']['joint']
            assert abs(scores['official_head']['nonpa_mm']-base['mpjpe']) < .001
            assert abs(scores['official_head']['pa_mm']-base['pa']) < .001
            rows.append(dict(pair=pair, subject=sample['subject'], split=split, scores=scores,
                        tri_mid_mm=float(1000*np.linalg.norm(center-gt_mid)),
                        retries=[m for m in MODES if choices[pair,m]['retry']]))
    matched = [r for r in rows if all(m in r['scores'] for m in METHODS)]
    primary = [r for r in matched if not r['retries']]
    midpoint = np.array([r['tri_mid_mm'] for r in rows])
    wins = {}
    for other in ('official_head', 'torso_init', 'shoulder_init'):
        wins[other] = {k:sum(r['scores']['shoulder_soft'][k] < r['scores'][other][k] for r in matched)
                       for k in ('pa_mm', 'nonpa_mm', 'head_mm')}
    write(RUN/'evidence/results.json', dict(rows=rows, joint_order=[prev.ref.common.NAMES[i] for i in obs],
        all_matched=summarize(matched), primary_matched=summarize(primary),
        by_split={s:summarize([r for r in matched if r['split']==s]) for s in ('test','validation')},
        shoulder_soft_better_than=wins, midpoint_rmse_mm=float(np.sqrt(np.mean(midpoint**2))),
        midpoint_mean_mm=float(midpoint.mean()), midpoint_max_mm=float(midpoint.max()),
        midpoint_max_pair=rows[midpoint.argmax()]['pair'], input_sha256=digests, exit_status=0))
    print(summarize(matched))


if __name__ == '__main__':
    main()
