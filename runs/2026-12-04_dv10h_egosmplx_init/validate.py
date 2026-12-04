"""Run DV10h stages and score the frozen RWfull pairs against the published control."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
from egosmplx_pipeline.io import read, sha, write

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
PUBLISHED = ROOT / 'runs/2026-12-04_rwfull_validation/evidence/results.json'
TRUTH = ROOT / 'outputs/stereo_wrist_candidates_20261123/validation_truth.json'


def postprocess(output, workers):
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    model_paths = read(ROOT / 'configs/pipeline.head01.developer.json')['paths']
    report = output / 'commands'
    report.mkdir()
    (output / 'mano_data').symlink_to(Path(model_paths['wilor_repo']) / 'mano_data', target_is_directory=True)
    script = RUN / 'post.py'
    tasks = list(read(output / 'validation_inputs.json')['shards'])

    def invoke(stage, *items):
        label = '_'.join((stage, *items))
        is_hand = stage == 'hands'
        command = ['-Bu', str(script), stage, str(output), *items]
        if stage == 'early':
            restart = output / 'arms' / items[0] / 'fit.json'
            if restart.is_file():
                prior = read(restart)
                assert prior['exit_status'] == 0 and sha(restart.parent / 'checkpoints.npz') == prior['parameters_sha256']
                write(report / f'{label}.json', dict(command=['<BODY_PYTHON>', '-Bu', str(script.relative_to(ROOT)),
                      'early', '<OUTPUT>', *items], exit_status=0, previous_run=True))
                return 0
        started = monotonic()
        environment = dict(env, CUDA_VISIBLE_DEVICES=os.environ.get('DOWNSIGHT_WILOR_DEVICE', '0'),
                           PYTHONPATH=os.pathsep.join((str(ROOT), model_paths['wilor_repo']))) if is_hand else env
        with (report / f'{label}.log').open('xb') as log:
            status = subprocess.run([model_paths['wilor_python'] if is_hand else sys.executable, *command],
                                    cwd=output if is_hand else ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        public = ['<WILOR_PYTHON>' if is_hand else '<BODY_PYTHON>', '-Bu', str(script.relative_to(ROOT)),
                  stage, '<OUTPUT>', *items]
        write(report / f'{label}.json', dict(command=public, exit_status=status.returncode, elapsed_seconds=monotonic()-started))
        print(label, status.returncode, flush=True)
        return status.returncode

    with ThreadPoolExecutor(max_workers=workers) as pool:
        seed = pool.submit(invoke, 'seed')
        fitted = [pool.submit(invoke, 'early', shard) for shard in tasks]
        hands = invoke('hands') if seed.result() == 0 else 1
        return 2 if any(code != 0 for code in [hands, *(task.result() for task in fitted)]) else 0


def select(output, workers):
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    tasks = list(read(output / 'validation_inputs.json')['shards'])

    def invoke(work):
        shard, part = work
        report = output / 'commands' / f'select_{shard}_{part}'
        args = ['-Bu', str(RUN / 'post.py'), 'select', str(output), shard, part, '2']
        started = monotonic()
        with report.with_suffix('.log').open('xb') as log:
            status = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        write(report.with_suffix('.json'), dict(command=['<BODY_PYTHON>', '-Bu', str((RUN/'post.py').relative_to(ROOT)),
               'select', '<OUTPUT>', shard, part, '2'], exit_status=status.returncode, elapsed_seconds=monotonic()-started))
        print(shard, part, status.returncode, flush=True)
        return status.returncode

    with ThreadPoolExecutor(max_workers=workers) as pool:
        codes = list(pool.map(invoke, [(shard, part) for shard in tasks for part in ('0', '1')]))
    return 0 if not any(codes) else 2


def score(output):
    import runpy
    import torch
    from post import NETWORK_RUN

    torch.set_num_threads(1)
    v7 = runpy.run_path(str(NETWORK_RUN / 'fit.py'))['v7']
    control = read(PUBLISHED)
    assert sha(TRUTH) == control['truth_sha256']
    truth = read(TRUTH)
    indices = np.asarray(v7.prev.ref.common.NATIVE_IDS)[v7.prev.ref.common.OBS]
    observations = v7.prev.ref.common.OBS
    predictions = {}
    for manifest in (output / 'manifests').glob('*.json'):
        for item in read(manifest)['items']:
            key = item['dv3']['pair']
            file = manifest.parent / item['prediction']['file']
            assert key not in predictions and sha(file) == item['prediction']['sha256']
            predictions[key] = file
    assert set(predictions) == set(truth)
    rows = {}
    for record in sorted((output / 'selected').glob('*.json')):
        result = read(record)
        key = result['pair']
        assert key in truth and key not in rows and result['exit_status'] == 0
        pose = record.with_suffix('.npz')
        assert sha(pose) == result['file_sha256']
        with np.load(pose, allow_pickle=False) as params, np.load(predictions[key], allow_pickle=False) as prediction:
            assert np.array_equal(params['betas'], prediction['betas'].reshape(10))
            joints = params['joints'][indices]
        target = np.asarray(truth[key]['gt'])[observations]
        err = 1000*np.linalg.norm(joints-target, axis=1)
        aligned = 1000*np.linalg.norm(v7.prev.align(joints, target)-target, axis=1)
        assert np.isfinite(err).all() and np.isfinite(aligned).all()
        method = dict(nonpa_mm=float(err.mean()), pa_mm=float(aligned.mean()),
                      joint_errors_mm=err.tolist(), joint_pa_mm=aligned.tolist())
        rows[key] = dict(result, subject=truth[key]['subject'], network=method,
                         original={name: control['rows'][key]['dv10h'][name] for name in ('nonpa_mm', 'pa_mm')})
    assert rows
    stats = {method: {metric: float(np.mean([row[method][metric] for row in rows.values()]))
                      for metric in ('nonpa_mm', 'pa_mm')}
             for method in ('original', 'network')}
    missing = sorted(set(truth) - set(rows))
    write(output / 'results.json', dict(pairs=len(rows), total=len(truth), missing=missing, summary=stats,
          statuses=dict(Counter(r['stage'] for r in rows.values())), matched=dict(Counter(len(r['matched']) for r in rows.values())),
          final_betas_equal_to_network_pairs=len(rows), max_reload_error_m=max(r['reload_max_m'] for r in rows.values()),
          baseline_sha256=sha(PUBLISHED),
          truth_sha256=sha(TRUTH), rows=rows, exit_status=2 if missing else 0))
    print(stats, len(rows), '/', len(truth), flush=True)
    return 2 if missing else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('postprocess', 'select', 'score'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.stage == 'score':
        sys.exit(score(output))
    sys.exit((postprocess if args.stage == 'postprocess' else select)(output, args.workers))
