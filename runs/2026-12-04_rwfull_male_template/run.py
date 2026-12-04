"""Run and score both frozen RWfull pipelines with the SMPL-X male mean template."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
import runpy
import subprocess
import sys
from time import monotonic

import numpy as np
from egosmplx_pipeline.io import read, sha, write

from body_fit import ROOT, RUN, NETWORK, REFERENCE, male_setup
from post import completed_body, post as arm_workflow

CONTROL = ROOT / 'runs/2026-12-04_rwfull_validation/evidence/results.json'
TRUTH = ROOT / 'outputs/stereo_wrist_candidates_20261123/validation_truth.json'
METHODS = ('dv3', 'dv10h_body')


def shards():
    return sorted(int(path.stem.split('_')[1]) for path in (REFERENCE / 'body').glob('input_*.json'))


def body(output, workers, retry=False):
    logs = output / ('retry_commands' if retry else 'body_commands')
    logs.mkdir(parents=True)
    entries = [(method, shard) for method in METHODS for shard in shards()]
    if retry:
        entries = [(m, n) for m, n in entries if read(output/m/str(n)/'selection.json')['exit_status'] == 2]

    def invoke(entry):
        method, shard = entry
        label = f'{method}_{shard}'
        flags = ['--retry'] if retry else []
        args = ['-Bu', str(RUN / 'body_fit.py'), str(output), method, str(shard), *flags]
        start = monotonic()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        with (logs / f'{label}.log').open('xb') as log:
            result = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        command = ['<BODY_PYTHON>', '-Bu', str((RUN/'body_fit.py').relative_to(ROOT)), '<OUTPUT>', method, str(shard), *flags]
        write(logs / f'{label}.json', dict(command=command, exit_status=result.returncode, elapsed_seconds=monotonic()-start))
        print(label, result.returncode, flush=True)
        return result.returncode

    with ThreadPoolExecutor(max_workers=workers) as pool:
        codes = list(pool.map(invoke, entries))
    return 0 if not any(codes) else 2


def prepare(output):
    data = read(REFERENCE / 'evidence/inputs.json')
    seen, records = set(), {}
    for shard in shards():
        path = REFERENCE / 'body' / f'input_{shard}.json'
        bundle = read(path)
        assert list(map(sha, bundle['cameras'])) == data['cameras']
        poses, fits = completed_body(output, 'dv10h_body', shard)
        reference = read(REFERENCE / 'body' / str(shard) / 'selection.json')
        assert [sample['pair'] for sample in bundle['items']] == [row['pair'] for row in reference['rows']]
        assert {sample['pair'] for sample in bundle['items']} == set(poses)
        prepared = read(REFERENCE / 'body' / str(shard) / 'prepared.json')['items']
        for original in prepared:
            pair = original['pair']
            assert pair not in seen and original == poses[pair]['row']
            seen.add(pair)
        destination = output / 'manifests' / f'{shard}.json'
        write(destination, bundle)
        records[str(shard)] = dict(manifest_sha256=sha(destination), fits=fits)
    assert seen == data['cases'].keys()
    write(output / 'validation_inputs.json', dict(shards=records, pairs=len(seen), validation_sha256=data['manifest_sha256'],
                                               camera_sha256=data['cameras'], rwfull_sha256=data['checkpoint_sha256']))
    write(output / 'model.json', dict(model='SMPL-X', gender='male', betas=[0.]*10))


def score(output):
    import torch

    v7 = runpy.run_path(str(NETWORK / 'fit.py'))['v7']
    model, _ = male_setup(v7.prev.ref.common.setup_model)()
    layer = model.layer['neutral'].eval()
    assert layer.gender.lower() == 'male'
    torch.set_num_threads(1)
    control = read(CONTROL)
    assert sha(TRUTH) == control['truth_sha256']
    truth = read(TRUTH)
    obs = v7.prev.ref.common.OBS
    indices = np.asarray(v7.prev.ref.common.NATIVE_IDS)[obs]
    rows = {key: dict(subject=entry['subject']) for key, entry in truth.items()}

    def errors(key, joints):
        guess = joints[indices]
        reference = np.asarray(truth[key]['gt'])[obs]
        raw = 1000*np.linalg.norm(guess-reference, axis=1)
        pa = 1000*np.linalg.norm(v7.prev.align(guess, reference)-reference, axis=1)
        assert np.isfinite(raw).all() and np.isfinite(pa).all()
        return dict(nonpa_mm=float(raw.mean()), pa_mm=float(pa.mean()), joint_nonpa_mm=raw.tolist(), joint_pa_mm=pa.tolist())

    for shard in shards():
        data, _ = completed_body(output, 'dv3', shard)
        reference = read(REFERENCE / 'dv3' / str(shard) / 'prepared.json')['items']
        for expected in reference:
            pair = expected['pair']
            if pair not in data:
                continue
            item = data[pair]
            assert expected == item['row'] and 'dv3' not in rows[pair]
            joints = v7.prev.ref.full_joints({name: param[None] for name, param in item['params'].items()}, layer, 0)
            rows[pair]['dv3'] = dict(errors(pair, joints), choice=item['selection']['choice'], checkpoint=item['selection']['checkpoint'])
    early = arm_workflow.arm_modules()
    reload_errors = []
    for path in sorted((output / 'selected').glob('*.json')):
        result = read(path)
        key = result['pair']
        pose = path.with_suffix('.npz')
        assert key in rows and 'dv10h' not in rows[key] and result['file_sha256'] == sha(pose)
        with np.load(pose, allow_pickle=False) as params:
            assert not params['betas'].any()
            _, joints = early.src.mesh(layer, params['pose'], {name: params[name] for name in ('betas', 'global0')})
            err = float(abs(joints-params['joints']).max())
            assert err < 5e-5
            reload_errors.append(err)
            rows[key]['dv10h'] = dict(errors(key, joints), status=result['stage'], matched=result['matched'], body=result['body'])
    metrics = ('nonpa_mm', 'pa_mm')
    summary, missing = {}, {}
    for method in ('dv3', 'dv10h'):
        paired = {key: row[method] for key, row in rows.items() if method in row}
        for key, row in paired.items():
            source = control['rows'][key][method]
            row['neutral_mean'] = {metric: source[metric] for metric in metrics}
        averages = {metric: float(np.mean([row[metric] for row in paired.values()])) for metric in metrics}
        original = {metric: float(np.mean([row['neutral_mean'][metric] for row in paired.values()])) for metric in metrics}
        summary[method] = dict(pairs=len(paired), neutral_mean=original, male_mean=averages,
                               delta_mm={metric: averages[metric]-original[metric] for metric in metrics})
        missing[method] = sorted(set(rows)-paired.keys())
    exit_status = 2 if any(missing.values()) else 0
    write(output/'results.json', dict(total=len(rows), summary=summary, missing=missing,
          subjects=dict(Counter(row['subject'] for row in rows.values())), measured_joints=len(indices),
          male_model_files=dict(read(output/'model.json')), max_geometry_reload_m=max(reload_errors),
          dv10h_status=dict(Counter(r['dv10h']['status'] for r in rows.values() if 'dv10h' in r)),
          dv10h_matched=dict(Counter(len(r['dv10h']['matched']) for r in rows.values() if 'dv10h' in r)),
          truth_sha256=sha(TRUTH), baseline_sha256=sha(CONTROL), rows=rows, exit_status=exit_status))
    print(summary, flush=True)
    return exit_status


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('body', 'retry', 'postprocess', 'select', 'score'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=24)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.stage in ('body', 'retry'):
        sys.exit(body(output, args.workers, args.stage == 'retry'))
    if args.stage == 'score':
        sys.exit(score(output))
    path = RUN.parent / '2026-12-04_dv10h_egosmplx_init' / 'validate.py'
    spec = importlib.util.spec_from_file_location('parallel_dv10h', path)
    workflow = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(workflow)
    workflow.RUN = RUN
    if args.stage == 'postprocess':
        prepare(output)
    sys.exit(getattr(workflow, args.stage)(output, args.workers))
