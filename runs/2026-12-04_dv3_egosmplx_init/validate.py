"""Run and score the EgoSMPLX-initialized DV3 on the frozen RWfull validation pairs."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

import numpy as np
from egosmplx_pipeline.io import read, sha, write

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
SOURCE = ROOT / 'outputs/rwfull_validation_20261204'
ORIGINAL = ROOT / 'runs/2026-12-04_rwfull_validation/evidence'
TRUTH = ROOT / 'outputs/stereo_wrist_candidates_20261123/validation_truth.json'


def prepare(output):
    prediction = read(output / 'network/prediction.json')
    assert prediction['exit_status'] == 0
    validation = read(SOURCE / 'evidence/inputs.json')
    observations = read(SOURCE / 'dv3_inputs.json')
    photos = validation['cases']
    assert set(observations) == set(photos) == set(prediction['predictions'])
    folders = sorted((SOURCE / 'dv3').iterdir(), key=lambda path: int(path.name))
    assert folders
    cameras = read(SOURCE / 'body/input_0.json')['cameras']
    assert list(map(sha, cameras)) == validation['cameras']
    assert validation['manifest_sha256'] == read(ORIGINAL / 'results.json')['manifest_sha256']
    seen, receipts = set(), {}
    for folder in folders:
        prepared = folder / 'prepared.json'
        snapshot = read(folder / 'inputs.json')
        selection = read(folder / 'selection.json')
        assert sha(prepared) == snapshot['solver_input_sha256']
        assert sha(folder / 'selected.npz') == selection['selected_sha256']
        assert snapshot['camera_sha256'] == validation['cameras']
        assert snapshot['source_protocol_sha256'] == validation['protocol_sha256']
        rows = read(prepared)['items']
        items = []
        for row, saved, seed in zip(rows, selection['rows'], snapshot['seeds']):
            pair = row['pair']
            assert pair == saved['pair'] == seed['pair'] and pair not in seen and saved['status'] == 'ok'
            seen.add(pair)
            case = photos[pair]
            assert case['images'] == seed['image_sha256'] == list(map(sha, case['paths']))
            assert all(row[key] == observations[pair][key] for key in row if key != 'initial_body_rotation')
            entry = prediction['predictions'][pair]
            assert entry['image_sha256'] == case['images'][0]
            params = output / 'network' / entry['file']
            items.append(dict(dv3=row, images=case['paths'], prediction=dict(entry, file=str(params))))
        assert len(rows) == len(selection['rows']) == len(snapshot['seeds']) == len(items)
        manifest = output / 'manifests' / (folder.name + '.json')
        write(manifest, dict(cameras=cameras, items=items))
        receipts[folder.name] = dict(frozen_prepared_sha256=sha(prepared), new_manifest_sha256=sha(manifest),
                                    original_selected_sha256=selection['selected_sha256'], pairs=len(items))
    assert seen == set(photos)
    write(output / 'validation_inputs.json', dict(shards=receipts, pairs=len(seen), exit_status=0,
          camera_sha256=validation['cameras'], protocol_sha256=validation['protocol_sha256'],
          dataset_manifest_sha256=validation['manifest_sha256'], rwfull_sha256=validation['checkpoint_sha256']))
    return list(receipts)


def run_shards(output, shards, workers, positive_depth_start=False):
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                       PYTHONPATH=str(ROOT), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')

    def invoke(shard):
        input_path = output / 'manifests' / (shard + '.json')
        destination = output / 'dv3' / shard
        flags = ['--positive-depth-start'] if positive_depth_start else []
        args = ['-Bu', str(RUN / 'fit.py'), str(input_path), str(destination), *flags]
        started = time.monotonic()
        with (output / f'fit_{shard}.log').open('xb') as log:
            process = subprocess.run([sys.executable, *args], cwd=ROOT, env=environment,
                                     stdout=log, stderr=subprocess.STDOUT)
        public = ['<BODY_PYTHON>', '-Bu', str((RUN / 'fit.py').relative_to(ROOT)),
                  f'<OUTPUT>/manifests/{shard}.json', f'<OUTPUT>/dv3/{shard}', *flags]
        result = dict(command=public, exit_status=process.returncode, seconds=time.monotonic() - started)
        write(output / f'fit_{shard}.json', result)
        print(f'Shard {shard}: exit {process.returncode}', flush=True)
        return process.returncode

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return 0 if all(code == 0 for code in list(pool.map(invoke, shards))) else 2


def retry(output, workers):
    destination = output / 'retry'
    destination.mkdir()
    shards = []
    for shard in read(output / 'validation_inputs.json')['shards']:
        results = read(output / 'dv3' / shard / 'selection.json')
        pairs = {row['pair'] for row in results['rows'] if row['status'] == 'no feasible checkpoint'}
        if pairs:
            manifest = read(output / 'manifests' / (shard + '.json'))
            manifest['items'] = [item for item in manifest['items'] if item['dv3']['pair'] in pairs]
            assert len(manifest['items']) == len(pairs)
            write(destination / 'manifests' / (shard + '.json'), manifest)
            shards.append(shard)
    return run_shards(destination, shards, workers, positive_depth_start=True)


def score(output):
    import torch

    # Archived modules import their own solver as "fit".
    v7 = runpy.run_path(str(RUN / 'fit.py'))['v7']
    torch.set_num_threads(1)
    original = read(ORIGINAL / 'results.json')
    assert sha(TRUTH) == original['truth_sha256']
    truth = read(TRUTH)
    validation = read(output / 'validation_inputs.json')
    assert set(truth) == set(original['rows'])
    prev = v7.prev
    model, _ = prev.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    obs = prev.ref.common.OBS
    indices = np.asarray(prev.ref.common.NATIVE_IDS)[obs]
    rows, failures, initial_failures, commands = {}, {}, {}, {}
    tasks = [(output, shard) for shard in validation['shards']]
    retry_output = output / 'retry'
    tasks.extend((retry_output, path.stem) for path in sorted((retry_output / 'manifests').glob('*.json')))
    for attempt, shard in tasks:
        is_retry = attempt == retry_output
        receipt = validation['shards'][shard]
        path = attempt / 'dv3' / shard
        command = read(attempt / f'fit_{shard}.json')
        commands[f'retry/{shard}' if is_retry else shard] = command
        assert read(path / 'protocol.json') == read(SOURCE / 'dv3' / shard / 'protocol.json')
        selection = read(path / 'selection.json')
        assert command['exit_status'] == selection['exit_status']
        original_manifest = output / 'manifests' / (shard + '.json')
        assert sha(original_manifest) == receipt['new_manifest_sha256']
        source_rows = read(SOURCE / 'dv3' / shard / 'prepared.json')['items']
        if is_retry:
            pairs = {row['pair'] for row in selection['rows']}
            assert pairs and pairs <= initial_failures.keys()
            retry_manifest = read(attempt / 'manifests' / (shard + '.json'))
            expected = read(original_manifest)
            expected['items'] = [item for item in expected['items'] if item['dv3']['pair'] in pairs]
            assert retry_manifest == expected and len(expected['items']) == len(pairs)
            source_rows = [row for row in source_rows if row['pair'] in pairs]
        else:
            assert len(selection['rows']) == receipt['pairs']
        prepared = read(path / 'prepared.json')['items']
        initialized = read(path / 'initialization.json')
        assert len(prepared) == len(source_rows) == len(initialized['ids']) == len(selection['rows'])
        path_to_poses = path / 'selected.npz'
        poses = {}
        if selection['selected_sha256'] is not None:
            assert sha(path_to_poses) == selection['selected_sha256']
            with np.load(path_to_poses, allow_pickle=False) as saved:
                poses = dict(saved)
        for source, item, saved in zip(source_rows, prepared, selection['rows']):
            key = item['pair']
            assert key == saved['pair'] and key not in rows
            if is_retry:
                assert key in failures
            else:
                assert key not in failures
            assert {name: value for name, value in item.items() if name not in ('ego_betas', 'ego_body_pose')} == source
            initial = initialized['initialization'][key]
            assert initial['head_alignment_error_m'] < 2e-6
            if saved['status'] != 'ok':
                failures[key] = saved
                if not is_retry:
                    initial_failures[key] = saved
                continue
            if is_retry:
                del failures[key]
            i = saved['index']
            assert np.array_equal(poses['betas'][i], np.asarray(item['ego_betas'], dtype=np.float32))
            assert not poses['body_pose'][i, [9, 10, 11, 14]].any()
            assert saved['loss'] <= saved['adam_loss'] + 2e-6
            target = np.asarray(truth[key]['gt'])[obs]
            joints = prev.ref.full_joints(poses, layer, i)[indices]
            errors = 1000 * np.linalg.norm(joints - target, axis=1)
            aligned = 1000 * np.linalg.norm(prev.align(joints, target) - target, axis=1)
            assert np.isfinite(errors).all() and np.isfinite(aligned).all()
            baseline = original['rows'][key]['dv3']
            rows[key] = dict(subject=truth[key]['subject'], original={k: baseline[k] for k in ('nonpa_mm', 'pa_mm')},
                             network=dict(nonpa_mm=float(errors.mean()), pa_mm=float(aligned.mean()),
                                          joint_errors_mm=errors.tolist(), joint_pa_mm=aligned.tolist()),
                             seed=dict(head_alignment_error_m=initial['head_alignment_error_m'],
                                       clipped_joints=initial['clipped_joints'],
                                       depth_start_shift_m=initial.get('depth_start_shift_m', 0.)), **saved)
    assert set(rows) | set(failures) == set(truth)
    metrics = ('nonpa_mm', 'pa_mm')

    def summary(subset):
        return {name: {metric: float(np.mean([row[name][metric] for row in subset])) for metric in metrics}
                for name in ('original', 'network')}

    assert rows
    stats = summary(list(rows.values()))
    write(output / 'results.json', dict(pairs=len(rows), total=len(truth), summary=stats,
          change_mm={metric: stats['network'][metric] - stats['original'][metric] for metric in metrics},
          network_lower_pairs={metric: sum(r['network'][metric] < r['original'][metric] for r in rows.values())
                               for metric in metrics},
          per_subject={subject: summary([r for r in rows.values() if r['subject'] == subject])
                       for subject in sorted({r['subject'] for r in rows.values()})},
          checkpoint_counts=dict(Counter(r['checkpoint'] for r in rows.values())),
          candidate_counts=dict(Counter(r['choice'] for r in rows.values())),
          clipped_pairs=sum(bool(r['seed']['clipped_joints']) for r in rows.values()),
          max_initial_head_alignment_error_m=max(r['seed']['head_alignment_error_m'] for r in rows.values()),
          max_adam_rescore_abs_difference=max(r['adam_rescore_abs_difference'] for r in rows.values()),
          truth_sha256=sha(TRUTH), baseline_evidence_sha256=sha(ORIGINAL / 'results.json'),
          fits=commands, initial_failures=initial_failures, failures=failures, rows=rows,
          exit_status=0 if not failures else 2))
    print(stats, flush=True)
    return 0 if not failures else 2


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit', 'retry', 'score'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.stage == 'fit':
        code = run_shards(output, prepare(output), args.workers)
    elif args.stage == 'retry':
        code = retry(output, args.workers)
    else:
        code = score(output)
    sys.exit(code)
