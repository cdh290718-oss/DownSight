"""Measure the complete val142 combination search on shared single-side candidates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import monotonic, process_time

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
HISTORY = ROOT / 'runss/2026-12-03_v9h_validation_speed'
sys.path.insert(0, str(HISTORY))
import score


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def measure():
    key = 'val142'
    shard = (int(key[3:]) - 1) % 16
    rw = score.load('shoulder_fixture', score.RUN / '2026-12-03_v9h_cpu/rw.py')
    rw.OUT, rw.BODY = score.SOURCE, score.SOURCE / 'body'
    early, cases, folder, dest, cfg, cameras_for = rw.bind(shard)
    score.handle_unobserved_pixel_groups()
    sys.path.insert(0, str(score.FAST))
    from collision_cpu import intersections
    from fit_arms import prior

    geometry = sys.modules['geometry_terms']
    geometry.strict_intersections = sys.modules['fit_arms'].strict_intersections = intersections
    score.cache_smplx_conversion(geometry)
    expected = score.read(score.SOURCE / 'rows' / f'{key}.json')
    previous = score.read(ROOT / 'outputs/v9h_validation_speed/batch/rows' / f'{key}.json')
    assert expected['choice'] is None and previous['choice'] is None
    assert score.sha(score.TRUTH) == score.read(score.REF)['truth_sha256']

    src = early.src
    model, camera_type = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    rest = (layer.J_regressor @ layer.v_template).numpy().astype(float)
    means = layer.pose_mean.numpy().reshape(-1, 3)[25:]
    neutral = np.zeros((53, 3), np.float32)
    neutral[23:] = -means
    _, rest_hands = src.mesh(layer, neutral, dict(betas=np.zeros(10), global0=np.zeros(3)))
    case = cases[key]
    pack = case['pack']
    camera_files = cameras_for()
    cameras = [camera_type(path) for path in camera_files]
    sample = score.read(score.SOURCE / 'evidence/hands.json')['samples'][key]
    sides = [side for side in score.SIDES if sample[side]['status'] == 'WiLoR']
    assert sides == expected['matched'] == previous['matched']
    receipts = early.gate.receipts_for_attachment(key, sample)

    def attach(pose):
        world = prior.fk(pose, pack, rest, layer.parents.numpy())[1]
        return src.attach(pose, layer, means, rest_hands, case['views'], receipts, key, world)[0]

    def mesh(pose):
        return src.mesh(layer, pose, pack)

    incoming = attach(case['body'])
    forearm = dest / 'v9h' / f'{key}_forearm.json'
    trial_forearm = ROOT / 'outputs/v9h_validation_speed/batch' / str(shard) / 'v9h' / forearm.name
    assert score.sha(forearm) == score.sha(trial_forearm)
    obs = src.v3.prev.ref.common.OBS
    indices = np.asarray(src.v3.prev.ref.common.NATIVE_IDS)[obs]
    target = np.asarray(score.read(score.TRUTH)[key]['gt'])[obs]
    result = {
        'sample': key,
        'threads': torch.get_num_threads(),
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'inputs': {
            'body_archive_sha256': score.sha(folder / 'selected.npz'),
            'prepared_sha256': score.sha(folder / 'prepared.json'),
            'protocol_sha256': score.sha(folder / 'protocol.json'),
            'camera_sha256': [score.sha(path) for path in camera_files],
            'wilor_archive_sha256': {side: sample[side]['sha256'] for side in sides},
            'incoming_pose_sha256': digest(incoming),
            'forearm_sha256': score.sha(forearm),
            'truth_sha256': score.sha(score.TRUTH),
        },
        'archive': {
            label: {k: row.get(k) for k in (
                'joint_seconds', 'pairs', 'witnessed_rejections', 'status',
                'pose_sha256', 'pa_mm', 'nonpa_mm'
            )}
            for label, row in [('baseline', expected), ('trial', previous)]
        },
        'runs': {},
    }

    baseline_path = score.FAST / 'fast_cpu.py'
    trial_path = HISTORY / 'trial_selector.py'
    candidates = {}
    candidate_audit = {}
    for label, path, reference in [('baseline', baseline_path, expected), ('trial', trial_path, previous)]:
        selector = score.load(f'retest_{label}', path)
        generate = selector.arm_candidates
        clock = []
        progress = []
        pair_count = 0

        def shared_candidates(side, *args):
            audit = args[-1]
            if side not in candidates:
                assert label == 'baseline'
                candidates[side] = generate(side, *args)
                candidate_audit[side] = audit.copy()
            else:
                audit.update(candidate_audit[side])
            return candidates[side]

        def sample_clock():
            wall = monotonic()
            clock.append((wall, process_time()))
            return wall

        def attach_with_progress(pose):
            nonlocal pair_count
            if sys._getframe(1).f_code is selector.select.__code__:
                pair_count += 1
                if pair_count == 1 or pair_count % 512 == 0:
                    wall, cpu = clock[1]
                    checkpoint = dict(
                        completed=pair_count - 1,
                        wall_s=monotonic() - wall,
                        process_cpu_s=process_time() - cpu,
                    )
                    progress.append(checkpoint)
                    print(label, json.dumps(checkpoint), flush=True)
            return attach(pose)

        selector.arm_candidates = shared_candidates
        selector.monotonic = sample_clock
        print(f'{label} start', flush=True)
        final, receipt = selector.select(
            None, incoming, case=case, matched_hands=sides, model=model,
            camera_type=camera_type, cameras=cameras, cfg=cfg, mesh=mesh,
            attach=attach_with_progress,
        )
        assert len(clock) == 3
        assert set(candidates) == {0, 1}
        assert all(row['flagged'] for row in receipt['audit'].values())
        joints = mesh(final)[1][indices]
        errors = 1000 * np.linalg.norm(joints - target, axis=1)
        pa_errors = 1000 * np.linalg.norm(src.v3.prev.align(joints, target) - target, axis=1)
        np.testing.assert_array_equal(errors, reference['joint_errors_mm'])
        np.testing.assert_array_equal(pa_errors, reference['joint_pa_mm'])
        assert pair_count == receipt['combinations_checked'] == reference['pairs']
        assert receipt['status'] == reference['status']
        assert receipt.get('witnessed_rejections') == reference.get('witnessed_rejections')
        assert digest(final) == reference['pose_sha256']
        wall_s = clock[2][0] - clock[1][0]
        assert abs(wall_s - receipt['joint_seconds']) < 1e-9
        result['runs'][label] = {
            'selector_sha256': score.sha(path),
            'candidate_counts': {side: row['joint_eligible'] for side, row in receipt['audit'].items()},
            'candidate_grid_deg': {side: row['grid_step_deg'] for side, row in receipt['audit'].items()},
            'setup_wall_s': receipt['coarse_seconds'],
            'joint_wall_s': wall_s,
            'joint_process_cpu_s': clock[2][1] - clock[1][1],
            'pairs': pair_count,
            'witnessed_rejections': receipt.get('witnessed_rejections'),
            'status': receipt['status'],
            'pose_sha256': digest(final),
            'winning_axial_deg': receipt['coarse']['axial_deg'],
            'winning_mesh_counts': receipt['coarse']['whole'],
            'joint_errors_mm': errors.tolist(),
            'joint_pa_mm': pa_errors.tolist(),
            'nonpa_mm': float(errors.mean()),
            'pa_mm': float(pa_errors.mean()),
            'progress': progress,
        }
        print(label, 'finished', json.dumps({
            k: result['runs'][label][k]
            for k in ('joint_wall_s', 'joint_process_cpu_s', 'pairs', 'status')
        }), flush=True)
    baseline, trial = result['runs'].values()
    for field in ('candidate_counts', 'pairs', 'status', 'pose_sha256', 'winning_axial_deg',
                  'winning_mesh_counts', 'joint_errors_mm', 'joint_pa_mm'):
        assert baseline[field] == trial[field], field
    result['trial_delta_s'] = {
        field: trial[field] - baseline[field] for field in ('joint_wall_s', 'joint_process_cpu_s')
    }
    result['trial_delta_percent'] = {
        field: delta / baseline[field] * 100 for field, delta in result['trial_delta_s'].items()
    }
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    result = measure()
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
