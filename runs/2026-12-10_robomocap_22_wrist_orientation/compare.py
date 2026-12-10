"""Compare wrist orientation before and after WiLoR on the same RoboMoCap frames."""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUTPUTS = ROOT / 'outputs'
BASELINE = OUTPUTS / 'robomocap_10h_3s_20261208'
POINTS_22 = OUTPUTS / 'robomocap_v10h_official22_full_20261209'
OFFICIAL = OUTPUTS / 'robomocap_wrist_convention_check_20261209/input/smplx.npz'
PAIR_AUDIT = OUTPUTS / 'robomocap_wilor_official_comparison_20261210/verification.json'
SIDES = ('left', 'right')


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rotations(poses, roots, parents):
    global_rot = Rotation.from_rotvec(poses[:, 21]).as_matrix() @ Rotation.from_rotvec(roots).as_matrix()
    local = Rotation.from_rotvec(poses[:, :21].reshape(-1, 3)).as_matrix().reshape(-1, 21, 3, 3)
    world = [global_rot]
    for i, parent in enumerate(parents[1:22], 1):
        world.append(world[parent] @ local[:, i - 1])
    return np.stack(world, axis=1)


def angle(a, b):
    difference = a.swapaxes(-1, -2) @ b
    values = np.rad2deg(Rotation.from_matrix(difference.reshape(-1, 3, 3)).magnitude())
    return values.reshape(difference.shape[:-2])


def body_only(keys):
    by_key = {}
    input_hashes = {}
    for receipt_path in sorted((POINTS_22 / 'body').glob('*/selection.json')):
        bundle = receipt_path.parent / 'selected.npz'
        receipt = read(receipt_path)
        assert receipt['exit_status'] == 0 and digest(bundle) == receipt['selected_sha256']
        input_hashes[str(bundle.relative_to(ROOT))] = receipt['selected_sha256']
        with np.load(bundle, allow_pickle=False) as data:
            for row in receipt['rows']:
                assert row['status'] == 'ok'
                i = row['index']
                p = np.vstack([data[k][i].reshape(-1, 3) for k in ('body_pose', 'delta', 'translation')])
                by_key[row['pair']] = p, data['global0'][i]
    assert set(by_key) == set(keys)
    items = [by_key[k] for k in keys]
    return np.stack([item[0] for item in items]), np.stack([item[1] for item in items]), input_hashes


def stats(values):
    return dict(median=float(np.median(values)), p90=float(np.percentile(values, 90)), max=float(values.max()))


def cohorts(metrics, membership):
    result = {}
    for name, mask in membership.items():
        selected = dict(count=int(mask.sum()))
        for metric, values in metrics.items():
            selected[metric] = stats(values[mask])
        result[name] = selected
    return result


def main():
    render_path = POINTS_22 / 'render_verification.json'
    render = read(render_path)
    video = render['video']
    assert digest(ROOT / video['path']) == video['sha256']
    assert video['pts_identical'] and video['decode_exit_status'] == 0 and not render['temporal_smoothing']
    primary = read(BASELINE / 'comparison.json')['rows']
    replay = read(POINTS_22 / 'comparison.json')['rows']
    frames = np.array([r['frame'] for r in primary])
    ref_ids = [r['reference_index'] for r in primary]
    assert [(r['frame'], r['timestamp_s'], r['reference_index']) for r in primary] == [
        (r['frame'], r['timestamp_s'], r['reference_index']) for r in replay]
    assert frames.tolist() == [r['frame'] for r in render['frames']]
    keys = [f'robo{f:04d}' for f in frames]
    raw_path = BASELINE / 'smoothing_20261209/verified_poses.npz'
    with np.load(raw_path, allow_pickle=False) as data:
        raw, raw_root = data['pose'], data['global0'].reshape(-1, 3)
        assert np.array_equal(data['frames'], frames)
        assert not data['betas'].any()
    final = []
    for i, key in enumerate(keys):
        with np.load(POINTS_22 / 'poses' / f'{key}.npz', allow_pickle=False) as pack:
            x, root = pack['pose'], pack['global0']
            assert not pack['betas'].any()
        assert sha256(x.tobytes()).hexdigest() == render['frames'][i]['pose_sha256'] == replay[i]['pose_sha256']
        assert sha256(raw[i].tobytes()).hexdigest() == primary[i]['pose_sha256']
        assert render['frames'][i]['matched_hands'] == replay[i]['matched_hands']
        final.append((x, root))
    pose22, root22 = (np.stack(x) for x in zip(*final))
    body, body_root, body_hashes = body_only(keys)
    with np.load(ROOT.parent / 'EgoSMPLX/common/utils/human_model_files/smplx/SMPLX_NEUTRAL.npz',
                 allow_pickle=False) as data:
        parents = data['kintree_table'][0, :22].astype(int)
    assert parents[20:].tolist() == [18, 19]
    raw_rot = rotations(raw, raw_root, parents)[:, 20:]
    final_rot = rotations(pose22, root22, parents)[:, 20:]
    body_rot = rotations(body, body_root, parents)[:, 20:]
    session = read(BASELINE / 'window.json')['session']
    camera_path = BASELINE / session / 'cameras/poses.npz'
    assert digest(camera_path) == render['inputs']['camera_pose_sha256']
    with np.load(camera_path, allow_pickle=False) as data:
        world_to_left = np.linalg.inv(data['T_world_left_eye'][frames].astype(float))
    with np.load(OFFICIAL, allow_pickle=False) as data:
        assert data['wrist_names'].tolist() == ['left_wrist', 'right_wrist']
        ref = world_to_left[:, None] @ data['T_world_wrist'][ref_ids]
        official_local = data['body_pose'][ref_ids, 19:21]
        direct = data['hand_state_names'][data['hand_state'][ref_ids]] == 'ace_sample'
    orientation = ref[..., :3, :3]
    matched_raw = np.array([[s in r['matched_hands'] for s in SIDES] for r in primary])
    matched_22 = np.array([[s in r['matched_hands'] for s in SIDES] for r in replay])
    assert np.array_equal(np.any(pose22[:, 19:21] != 0, axis=-1), matched_22)
    wrist_local_deg = np.rad2deg(np.linalg.norm(np.stack((body[:, 19:21], pose22[:, 19:21],
                                                          raw[:, 19:21], official_local)), axis=-1))
    body_err, final_err, raw_err, between = (angle(a, b) for a, b in (
        (orientation, body_rot), (orientation, final_rot), (orientation, raw_rot), (final_rot, raw_rot)))
    previous = read(PAIR_AUDIT)
    assert previous['reference_motion_sha256'] == digest(OFFICIAL)
    for row in previous['frames']:
        i = int(np.searchsorted(frames, row['frame']))
        assert np.isclose(raw_err[i, SIDES.index(row['side'])], row['wilor_vs_official_wrist_deg'], atol=1e-4)
    metrics = dict(body22_vs_official=body_err, video22_vs_official=final_err,
                   original_vs_official=raw_err, video22_vs_original=between)
    both = matched_raw & matched_22
    all_hands = np.ones_like(both)
    summary = cohorts(metrics, dict(all_hands=all_hands, both_attached=both, both_attached_direct=both & direct,
                                    video22_attached=matched_22, original_attached=matched_raw,
                                    left_both_attached=both & [True, False],
                                    right_both_attached=both & [False, True],
                                    video22_unmatched=~matched_22, all_direct=direct))
    differences = final_err - raw_err
    summary['both_attached'].update(video22_closer=int((differences[both] < -.001).sum()),
                                    original_closer=int((differences[both] > .001).sum()),
                                    equal_within_point001_deg=int((np.abs(differences[both]) <= .001).sum()))
    rows = []
    for i, frame in enumerate(frames):
        t = primary[i]['timestamp_s'] - primary[0]['timestamp_s']
        for side, name in enumerate(SIDES):
            rows.append(dict(frame=int(frame), clip_s=t, side=name, original_attached=bool(matched_raw[i, side]),
                             video22_attached=bool(matched_22[i, side]), official_direct_sample=bool(direct[i, side]),
                             local_angles_deg=dict(zip(('body22', 'video22', 'original', 'official'),
                                                       wrist_local_deg[:, i, side].tolist())),
                             **{k: float(v[i, side]) for k, v in metrics.items()}))
    data = dict(video=video, render_sha256=digest(render_path), own_pose_sha256=digest(raw_path),
                official_motion_sha256=digest(OFFICIAL), camera_sha256=digest(camera_path),
                body_receipt_artifact_hashes=body_hashes, verified_previous_wilor_samples=len(previous['frames']),
                local_body_wrist_angle_max_deg=wrist_local_deg[0].max(axis=0).tolist(),
                statistics=summary, frames=rows, exit_status=0)
    (RUN / 'evidence/verification.json').write_text(json.dumps(data, indent=2) + '\n')
    print(json.dumps({name: {k: round(v['median'], 2) if isinstance(v, dict) else v for k, v in s.items()}
                      for name, s in summary.items()}, indent=2))


if __name__ == '__main__':
    main()
