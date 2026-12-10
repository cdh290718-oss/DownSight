"""Measure both fitted poses against the same 3D and in-frame pixel targets."""
import argparse
from collections import Counter
import hashlib
import importlib.util
from pathlib import Path

import cv2
import numpy as np
from smplx.joint_names import JOINT_NAMES
import torch

from egosmplx_pipeline.io import read, sha, write

spec = importlib.util.spec_from_file_location('robo_in_frame_worker', Path(__file__).with_name('experiment.py'))
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
ROOT, SOURCE, archive = worker.ROOT, worker.SOURCE, worker.archive
from score_window import JOINTS, align, references


def checked_observations(out, mask):
    keys = [row['pair'] for row in mask['frames']]
    names = mask['joint_names']
    seen, pixels, visibility = [], [], []
    for shard, digest in enumerate(mask['masked_input_sha256']):
        name = f'body/input_{shard}.json'
        assert sha(out / name) == digest and sha(SOURCE / name) == mask['original_input_sha256'][shard]
        old_items = read(SOURCE / name)['items']
        items = read(out / name)['items']
        baseline = SOURCE / 'body' / str(shard)
        trial = out / 'body' / str(shard)
        assert sha(baseline / 'protocol.json') == sha(trial / 'protocol.json')
        old_rows = read(baseline / 'prepared.json')['items']
        rows = read(trial / 'prepared.json')['items']
        assert len(old_items) == len(items) == len(old_rows) == len(rows)
        for old_item, item, old_row, row in zip(old_items, items, old_rows, rows):
            i = len(seen)
            assert old_item['pair'] == item['pair'] == old_row['pair'] == row['pair'] == keys[i]
            assert old_row['inputs'] == row['inputs']
            if not mask['frames'][i]['single_shoulder_seed']:
                for field in ('head_position', 'initial_body_rotation'):
                    np.testing.assert_array_equal(old_row[field], row[field])
            assert [p['name'] for p in item['points']] == [p['name'] for p in row['points']] == names
            original = np.asarray([p['xy'] for p in old_item['points']], dtype=float).transpose(1, 0, 2)
            xy = np.asarray([p['xy'] for p in row['points']], dtype=float).transpose(1, 0, 2)
            valid = np.asarray([p['valid'] for p in row['points']], dtype=bool).T
            expected = np.asarray([[n not in mask['frames'][i]['rejected'][eye] for n in names]
                                   for eye in archive.SIDES])
            np.testing.assert_array_equal(valid, expected)
            np.testing.assert_array_equal(xy[valid], original[valid])
            assert np.count_nonzero(xy[~valid]) == 0
            pixels.append(original)
            visibility.append(valid)
            seen.append(item['pair'])
    assert seen == keys
    return np.asarray(pixels), np.asarray(visibility)


def training_mask_check(mask, visibility, training):
    mapping_file, targets_file = training / 'joint_mapping.json', training / 'targets.npz'
    mapping = {row['smplx_id']: row['channel'] for row in read(mapping_file)['mapping']}
    assert mapping[15] == 317
    with np.load(targets_file, allow_pickle=False) as saved:
        assert saved['pairs'].tolist() == [row['pair'] for row in mask['frames']]
        training_mask = saved['mask'][..., [mapping[i] for i in mask['joint_order_smplx']]]
        head_counts = saved['mask'][..., mapping[15]].sum(axis=0)
    assert training_mask.shape == visibility.shape
    return dict(entries=visibility.size, mismatch_count=int(np.count_nonzero(visibility != training_mask)),
                head_channel=mapping[15], head_valid_by_eye=head_counts.tolist(),
                mapping_sha256=sha(mapping_file), targets_sha256=sha(targets_file))


def body_poses(folder):
    poses = {}
    for shard in range(read(folder / 'evidence/inputs.json')['shards']):
        store = folder / 'body' / str(shard)
        status = read(store / 'selection.json')
        path = store / 'selected.npz'
        assert status['exit_status'] == 0 and sha(path) == status['selected_sha256']
        with np.load(path, allow_pickle=False) as saved:
            for row in status['rows']:
                assert row['status'] == 'ok'
                i = row['index']
                blocks = [saved[k][i].reshape(-1, 3) for k in ('body_pose', 'delta', 'translation')]
                pose = np.vstack(blocks + [np.zeros((30, 3), dtype=blocks[0].dtype)])
                poses[row['pair']] = pose, {k: saved[k][i] for k in ('global0', 'betas')}
    return poses


def positions(folder, pairs, layer, mesh, ids12, mode):
    points, receipts = [], []
    body = body_poses(folder) if mode == 'body' else None
    for item in pairs:
        key = item['pair']
        if body is not None:
            pose, pack = body[key]
            row = None
        else:
            row = read(folder / 'rows' / f'{key}.json')
            path = folder / 'poses' / f'{key}.npz'
            with np.load(path, allow_pickle=False) as stored:
                pose = stored['pose']
                pack = {k: stored[k] for k in ('betas', 'global0')}
            assert hashlib.sha256(pose.tobytes()).hexdigest() == row['pose_sha256']
        assert not np.any(pack['betas'])
        with torch.no_grad():
            _, joints = mesh(layer, pose, pack)
        assert np.isfinite(joints[:22]).all()
        if row is not None:
            np.testing.assert_allclose(joints[ids12], row['joints_left_m'], rtol=0, atol=3e-6)
            receipts.append({k: row[k] for k in ('pose_sha256', 'status', 'matched')})
        points.append(joints[:22])
    return np.asarray(points, dtype=float), receipts


def frame_metrics(points, targets, ids12, pixels, valid, order, cameras, pairs, project):
    offset = (points - targets) * 1000
    joint = np.linalg.norm(offset, axis=2)
    pa = np.asarray([np.linalg.norm(align(g[ids12], t[ids12]) - t[ids12], axis=1) * 1000
                     for g, t in zip(points, targets)])
    trans = np.asarray([item['left_to_right'] for item in pairs])
    right = points @ trans[:, :3, :3].transpose(0, 2, 1) + trans[:, None, :3, 3]
    errors = []
    for e, (camera_joints, camera) in enumerate(zip((points, right), cameras)):
        xy = np.asarray([project(frame[order], camera)[0] for frame in camera_joints])
        errors.append(np.where(valid[:, e], np.sum((xy - pixels[:, e])**2, axis=-1), 0.).sum(axis=1))
    up = points[:, 15] - points[:, 12]
    target_up = targets[:, 15] - targets[:, 12]
    cosine = np.sum(up * target_up, axis=1) / (np.linalg.norm(up, axis=1) * np.linalg.norm(target_up, axis=1))
    return dict(
        non_pa_12_mm=joint[:, ids12].mean(axis=1),
        pa_12_mm=pa.mean(axis=1),
        non_pa_22_mm=joint.mean(axis=1),
        non_pa_21_without_head_mm=np.delete(joint, 15, axis=1).mean(axis=1),
        pelvis_mm=joint[:, 0], pelvis_signed_depth_mm=offset[:, 0, 2],
        head_mm=joint[:, 15], spine3_mm=joint[:, 9],
        neck_head_direction_deg=np.rad2deg(np.arccos(np.clip(cosine, -1., 1.))),
    ), joint, pa, np.sum(errors, axis=0)


def run(out, mode, training, skip_frame):
    window = read(SOURCE / 'window.json')
    pairs = window['pairs']
    mask = read(out / 'mask.json')
    pixels, visibility = checked_observations(out, mask)
    scores = read(SOURCE / 'comparison.json')
    ids12 = [JOINTS[name] for name in scores['joint_names']]
    targets, valid, delta, indices, metadata = references(ROOT, SOURCE / window['session'], pairs, list(range(22)))
    assert valid.all() and indices.tolist() == [r['reference_index'] for r in scores['rows']]
    training_check = training_mask_check(mask, visibility, training) if training is not None else None
    use = np.asarray([item['left_frame'] != skip_frame for item in pairs])
    assert use.sum() == len(pairs) - int(skip_frame is not None)
    pairs = [item for item, keep in zip(pairs, use) if keep]
    frames = [item['left_frame'] for item in pairs]
    included_masks = [item for item, keep in zip(mask['frames'], use) if keep]
    pixels, visibility = pixels[use], visibility[use]
    delta, indices, target = delta[use], indices[use], targets[0][use]
    audit = archive.load('robo_in_frame_score_mesh', ROOT / 'runs/2026-12-09_robomocap_silhouette_diagnosis/audit_robo.py')
    project = archive.load('robo_in_frame_score_projection', archive.SINGLE / 'prepare.py').signed_fisheye
    model, _ = audit.src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    cameras = [read(out / f'camera_{eye}.json') for eye in archive.SIDES]
    groups = {
        'all': np.ones(len(pairs), dtype=bool),
        'only_head_masked': np.array([len(row['rejected']['right']) == 1 for row in included_masks]),
        'right_shoulder_missing': np.array([row['single_shoulder_seed'] for row in included_masks]),
    }
    groups['other_point_also_masked'] = ~groups['only_head_masked']
    grouped, sequences, frame_errors = {}, {}, {}
    count = visibility.sum(axis=(1, 2))
    for name, folder in (('original', SOURCE), ('in_frame', out)):
        xyz, receipts = positions(folder, pairs, layer, audit.src.mesh, ids12, mode)
        metrics, joints, pa, px_sq = frame_metrics(xyz, target, ids12, pixels, visibility,
                                                 mask['joint_order_smplx'], cameras, pairs, project)
        if mode == 'final' and (folder / 'comparison.json').is_file():
            rows = {row['frame']: row for row in read(folder / 'comparison.json')['rows']}
            evaluator = [rows[frame] for frame in frames]
            np.testing.assert_allclose(joints[:, ids12], [r['joints_mm'] for r in evaluator], rtol=0, atol=.003)
            np.testing.assert_allclose(pa, [r['joints_pa_mm'] for r in evaluator], rtol=0, atol=.003)
        grouped[name] = {}
        for group, select in groups.items():
            summary = {k: float(v[select].mean()) for k, v in metrics.items()}
            summary['common_in_frame_2d_rmse_px'] = float(np.sqrt(px_sq[select].sum() / count[select].sum()))
            summary['per_joint_non_pa_mm'] = dict(zip(JOINT_NAMES[:22], joints[select].mean(axis=0).tolist()))
            grouped[name][group] = summary
        sequences[name] = metrics
        frame_errors[name] = dict(metrics={k: v.tolist() for k, v in metrics.items()},
                                  joint_non_pa_mm=joints.tolist(), joint_pa_12_mm=pa.tolist(),
                                  common_2d_sum_sq_px=px_sq.tolist(), poses=receipts,
                                  status_counts=dict(Counter(r['status'] for r in receipts)),
                                  hand_match_counts=dict(Counter(str(len(r['matched'])) for r in receipts)))
    deltas = {}
    for group, select in groups.items():
        difference = {key: (values - sequences['original'][key])[select]
                      for key, values in sequences['in_frame'].items()}
        deltas[group] = {key: dict(mean=float(values.mean()), median=float(np.median(values)),
                                  frames_lower=int(np.count_nonzero(values < 0)))
                         for key, values in difference.items()}
    result = dict(stage=mode, frames=frames, skipped_frame=skip_frame, scoring_camera='left',
                  joint_names_22=JOINT_NAMES[:22], joint_names_12=scores['joint_names'],
                  group_sizes={k: int(v.sum()) for k, v in groups.items()},
                  common_in_frame_counts=count.tolist(), reference_index=indices.tolist(),
                  max_reference_delta_ms=float(delta.max()), reference=metadata,
                  mask_sha256=sha(out / 'mask.json'), metrics=grouped, deltas_in_frame_minus_original=deltas,
                  per_frame=frame_errors)
    if training_check is not None:
        result['training_preflight_mask'] = training_check
    write(out / f'paired_{mode}.json', result)
    for name, groups in grouped.items():
        print(name, {k: round(v, 5) for k, v in groups['all'].items() if isinstance(v, float)}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--stage', choices=('body', 'final'), default='final')
    parser.add_argument('--training-preflight', type=Path)
    parser.add_argument('--skip-frame', type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    run(args.out.resolve(), args.stage, args.training_preflight, args.skip_frame)
