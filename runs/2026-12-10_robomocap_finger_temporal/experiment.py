"""Fill missing fingers and stabilize matched local rotations on a fixed wrist track."""
import argparse
import importlib.util
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from egosmplx_pipeline import golden_d_views as display
from egosmplx_pipeline.io import read, sha, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
RUNS = RUN.parent
BASELINE = ROOT / 'outputs/robomocap_wrist_flow_20261210'
SIDES = ('left', 'right')
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
SIGMAS = dict(fill=0., smooth_35ms=.035, smooth_55ms=.055, smooth_75ms=.075,
              smooth_95ms=.095)
HAND_SCALE, HAND_CENTER = 1100., np.array([190., 92.])


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def filter_fingers(pose, means, matched, times, sigma, prior, old):
    result = pose.copy()
    effective = old.model_rot((pose[:, 23:] + means).reshape(-1, 2, 15, 3))
    filtered = effective.copy()
    for side, observed in enumerate(matched.T):
        if not observed.any():
            continue
        knots = times[observed]
        samples = effective[observed, side]
        if sigma and len(knots) > 1:
            weights = prior.normalize(prior.time_kernel(knots, sigma))
            samples = old.smooth_rotations(samples, weights)
        if len(knots) == 1:
            filtered[:, side] = samples[0]
        else:
            query = times.clip(knots[0], knots[-1])
            for j in range(15):
                interpolator = Slerp(knots, Rotation.from_matrix(samples[:, j]))
                filtered[:, side, j] = interpolator(query).as_matrix()
        filtered[observed, side] = samples
    result[:, 23:] = old.rotvec(filtered).reshape(-1, 30, 3) - means
    assert np.array_equal(result[:, :23], pose[:, :23])
    return result


def palm_tips(j, orient, tip_ids):
    rel = j[:, tip_ids] - j[:, 20:22, None]
    return (rel @ orient) * 1000.


def metrics(pose, means, tips, baseline_tips, ref_tips, direct, matched, angle, old):
    rotations = old.model_rot((pose[:, 23:] + means).reshape(-1, 2, 15, 3))
    jump = angle(rotations[:-1], rotations[1:]).max(axis=2)
    tip_jump = np.linalg.norm(tips[1:] - tips[:-1], axis=-1).max(axis=2)
    tip_drift = np.linalg.norm(tips - baseline_tips, axis=-1).mean(axis=2)
    reference_error = np.linalg.norm(tips - ref_tips, axis=-1).mean(axis=2)
    pinch = np.linalg.norm(tips[:, :, 0] - tips[:, :, 1], axis=-1)
    changed = matched[:-1] ^ matched[1:]
    both = matched[:-1] & matched[1:]
    def split_p95(values, mask):
        return [float(np.percentile(v[s], 95)) if s.any() else None for v, s in zip(values.T, mask.T)]
    def split_mean(values, mask):
        return [float(np.mean(v[s])) if s.any() else None for v, s in zip(values.T, mask.T)]
    summary = dict(
        joint_step_p95_deg=np.percentile(jump, 95, axis=0).tolist(),
        joint_step_p95_at_match_switch_deg=split_p95(jump, changed),
        joint_step_p95_consecutive_matched_deg=split_p95(jump, both),
        tip_step_p95_mm=np.percentile(tip_jump, 95, axis=0).tolist(),
        matched_mean_tip_drift_mm=split_mean(tip_drift, matched),
        matched_p95_mean_tip_drift_mm=split_p95(tip_drift, matched),
        direct_reference_tip_error_mean_mm=split_mean(reference_error, direct),
        matched_direct_reference_tip_error_mean_mm=split_mean(reference_error, matched & direct),
        pinch_span_p95_minus_p05_mm=np.ptp(np.percentile(pinch, (5, 95), axis=0), axis=0).tolist(),
    )
    return summary, dict(joint_max_step_deg=jump.tolist(), max_tip_step_mm=tip_jump.tolist(),
                         tip_drift_mm=tip_drift.tolist(), direct_reference_tip_error_mm=reference_error.tolist(),
                         thumb_index_distance_mm=pinch.tolist())


def hand_basis(rest, names, side):
    wrist = rest[names.index(f'{side}_wrist')]
    along = display.unit(rest[names.index(f'{side}_middle1')] - wrist)
    across = rest[names.index(f'{side}_index1')] - rest[names.index(f'{side}_pinky1')]
    across = display.unit(across - (across @ along) * along)
    normal = np.cross(across, along)
    tilt = np.deg2rad(23.)
    return np.column_stack((across, along * np.cos(tilt) - normal * np.sin(tilt),
                            along * np.sin(tilt) + normal * np.cos(tilt)))


def hand_panel(vertices, faces, wrist_center, basis, label):
    v = (vertices - wrist_center) @ basis
    xy = np.rint((HAND_SCALE * v[:, :2] + HAND_CENTER) * 16).astype(np.int32)
    tri = v[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    colors = np.clip(162 + 62 * (n @ np.array([-.3, -.43, -.85])), 88, 235).astype(int)
    image = np.full((340, 380, 3), 243, np.uint8)
    for i in np.argsort(tri[..., 2].mean(axis=1))[::-1]:
        cv2.fillConvexPoly(image, xy[faces[i]], (int(colors[i]),) * 3, cv2.LINE_AA, shift=4)
    image[:34] = 42
    cv2.putText(image, label, (13, 23), cv2.FONT_HERSHEY_SIMPLEX, .55, (246,) * 3, 1, cv2.LINE_AA)
    return image


def render(out, rows, original, new, layer, orient, original_mesh, mesh, joints, cameras,
           receipt, encoder, ticks):
    from smplx.joint_names import JOINT_NAMES

    faces = np.asarray(layer.faces, np.int32)
    weights = layer.lbs_weights.numpy()
    rest = (layer.J_regressor @ layer.v_template).numpy()
    hand_faces, bases = [], []
    tip_ids = np.array([[JOINT_NAMES.index(f'{side}_{finger}') for finger in FINGERS] for side in SIDES])
    for i, side in enumerate(SIDES):
        indices = [20 + i, *range(25 + 15 * i, 40 + 15 * i)]
        hand_faces.append(faces[weights[faces][:, :, indices].sum(axis=2).mean(axis=1) >= .64])
        bases.append(hand_basis(rest, JOINT_NAMES, side))
    world_basis = np.asarray(receipt['basis'])
    origin = np.asarray(receipt['origin'])
    scale = receipt['display_scale_px_per_m']
    (out / 'frames').mkdir()
    (out / 'hands').mkdir()
    (out / 'comparison').mkdir()
    outputs = {k: [] for k in ('pose', 'comparison', 'hand_closeup')}
    images = [out / 'frames', out / 'comparison', out / 'hands']
    assert np.array_equal(original[:, :23], new[:, :23])
    minimum_tip_margin = np.inf
    for i, row in enumerate(rows):
        world = (mesh[i] @ cameras[i, :3, :3].T + cameras[i, :3, 3]) @ world_basis - origin
        key = f"{row['pair']}.jpg"
        panels = []
        for name, direction in (('Front', np.eye(3)), ('Side', display.SIDE)):
            image = display.panel(world @ direction, faces, scale)
            bar = np.full((34, display.W, 3), 42, np.uint8)
            cv2.putText(bar, f'Finger temporal / {name}', (15, 23),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (246,) * 3, 1, cv2.LINE_AA)
            panels.append(np.vstack((bar, image)))
        fixed = np.hstack(panels)
        previous = cv2.imread(str(BASELINE / 'frames' / key))
        assert previous is not None and previous.shape == fixed.shape
        old_panels, new_panels = [], []
        for j, side in enumerate(SIDES):
            basis = orient[i, j] @ bases[j]
            center = joints[i, 20 + j]
            tips = ((joints[i, tip_ids[j]] - center) @ basis)[:, :2] * HAND_SCALE + HAND_CENTER
            minimum_tip_margin = min(minimum_tip_margin, tips[:, 0].min(), (380. - tips[:, 0]).min(),
                                     (tips[:, 1] - 34.).min(), (340. - tips[:, 1]).min())
            old_panels.append(hand_panel(original_mesh[i], hand_faces[j], center, basis,
                                         f'{side.title()} / Previous'))
            new_panels.append(hand_panel(mesh[i], hand_faces[j], center, basis,
                                         f'{side.title()} / Finger temporal'))
        full_compare = np.vstack((previous, fixed))
        closeup = np.vstack((np.hstack(old_panels), np.hstack(new_panels)))
        for output, folder, image in zip(outputs.values(), images, (fixed, full_compare, closeup)):
            path = folder / key
            assert cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 94])
            output.append(path)
    encoder.OUT = out
    bins = Path(read(ROOT / 'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    end = receipt['video']['stream']['duration_ts']
    videos = {name: encoder.encode(bins, f'robomocap_finger_temporal_{name}', paths, ticks, end)
              for name, paths in outputs.items()}
    return videos, float(minimum_tip_margin)


def execute(out, selected):
    sys.path.insert(0, str(RUNS / '2026-12-09_robomocap_silhouette_diagnosis'))
    import audit_robo as audit
    from smplx.joint_names import JOINT_NAMES

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    prior = load('arm_temporal', RUNS / '2026-12-10_robomocap_arm_temporal/experiment.py')
    wrist = load('wrist_audit', RUNS / '2026-12-10_robomocap_22_wrist_orientation/compare.py')
    encoder = load('encoder', RUNS / '2026-12-02_video003_v8h_temporal/encode.py')
    receipt = read(prior.SOURCE / 'render_verification.json')
    assert sha(prior.SOURCE_VIDEO) == receipt['video']['sha256']
    baseline_receipt = read(BASELINE / 'verification.json')
    archive = BASELINE / 'wrist_flow_pose.npz'
    assert baseline_receipt['raw_video'] == receipt['video'] and sha(archive) == baseline_receipt['pose']['sha256']
    window = read(prior.SOURCE / 'window.json')
    rows = window['pairs']
    scores = read(prior.SOURCE / 'comparison.json')['rows']
    raw, raw_root, raw_beta, matched = prior.read_track(rows, receipt['frames'], scores)
    with np.load(archive, allow_pickle=False) as data:
        pose, root, beta, ids, ticks = (data[k] for k in ('pose', 'global0', 'betas', 'frame_ids', 'pts'))
    assert ids.tolist() == [r['left_frame'] for r in rows]
    assert ticks.tolist() == baseline_receipt['ticks']
    assert np.array_equal(matched, baseline_receipt['matched'])
    assert np.array_equal(pose[:, 23:], raw[:, 23:])
    assert np.array_equal(raw_root, root) and np.array_equal(raw_beta, beta)
    assert np.array_equal(np.any(pose[:, 23:].reshape(-1, 2, 45) != 0, axis=2), matched)
    time = ticks / 60000.
    session = audit.WORK / window['session']
    camera_path = session / 'cameras/poses.npz'
    assert sha(camera_path) == receipt['inputs']['camera_pose_sha256']
    with np.load(camera_path, allow_pickle=False) as data:
        cameras = data['T_world_left_eye'][ids].astype(float)
    model, _ = audit.src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    parents = layer.parents.numpy()[:22]
    mean = layer.pose_mean.numpy().reshape(55, 3)[25:]
    assert not layer.use_pca and mean.shape == (30, 3)
    old = audit.torso.old
    wrist_rot = wrist.rotations(pose, root, parents)[:, 20:22]
    tip_ids = np.array([[JOINT_NAMES.index(f'{side}_{finger}') for finger in FINGERS] for side in SIDES])

    # Construct candidates from the delivered poses and WiLoR receipts alone.
    choices = {'original': pose}
    for tag, sigma in SIGMAS.items():
        choices[tag] = filter_fingers(pose, mean, matched, time, sigma, prior, old)
    packs = [dict(global0=g, betas=b) for g, b in zip(root, beta)]
    tracks = {}
    for tag, track in choices.items():
        meshes, joints = (np.stack(v) for v in zip(*[audit.src.mesh(layer, p, pack) for p, pack in zip(track, packs)]))
        tracks[tag] = meshes, joints, palm_tips(joints, wrist_rot, tip_ids)
        np.testing.assert_array_equal(track[:, :23], pose[:, :23])
        np.testing.assert_allclose(joints[:, :22], tracks['original'][1][:, :22], atol=1e-6)

    ref_ids = [r['reference_index'] for r in scores]
    source_ref = wrist.OFFICIAL
    previous = read(RUNS / '2026-12-10_robomocap_22_wrist_orientation/evidence/verification.json')
    assert sha(source_ref) == previous['official_motion_sha256']
    with np.load(source_ref, allow_pickle=False) as data:
        official = np.concatenate((data['left_hand_pose'][ref_ids], data['right_hand_pose'][ref_ids]), axis=1)
        reference = pose.copy()
        reference[:, 23:] = official - mean
        direct = data['hand_state_names'][data['hand_state'][ref_ids]] == 'ace_sample'
    ref_j = np.stack([audit.src.mesh(layer, p, pack)[1] for p, pack in zip(reference, packs)])
    ref_tips = palm_tips(ref_j, wrist_rot, tip_ids)
    base_tips = tracks['original'][2]
    summary, per_frame = {}, {}
    for tag, track in choices.items():
        summary[tag], per_frame[tag] = metrics(track, mean, tracks[tag][2], base_tips, ref_tips, direct,
                                               matched, wrist.angle, old)
        print(tag, summary[tag], flush=True)
    videos = {}
    minimum_tip_margin = None
    if selected:
        mesh, joints, _ = tracks[selected]
        videos, minimum_tip_margin = render(out, rows, pose, choices[selected], layer, wrist_rot,
                                           tracks['original'][0], mesh, joints, cameras, receipt, encoder, ticks)
        target = out / 'finger_temporal_pose.npz'
        np.savez_compressed(target, pose=choices[selected], global0=root, betas=beta, frame_ids=ids, pts=ticks)
        videos['parameters'] = dict(path=str(target.relative_to(ROOT)), sha256=sha(target))
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip())
    write(out / 'verification.json', dict(exit_status=0, working_head=revision, worktree_dirty=dirty,
        script_sha256=sha(Path(__file__)), baseline_pose_sha256=sha(archive), raw_video=receipt['video'],
        camera_pose_sha256=sha(camera_path), official_hand_sha256=sha(source_ref),
        frame_ids=ids.tolist(), pts_ticks=ticks.tolist(), matched=matched.tolist(), official_direct=direct.tolist(),
        sigmas_sec=SIGMAS, selected=selected, summary=summary, per_frame=per_frame,
        locked_non_finger_pose_exact=True, locked_body_joint_centers_checked=True,
        closeup_fingertip_min_margin_px=minimum_tip_margin, videos=videos))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--render', choices=tuple(SIGMAS))
    args = parser.parse_args()
    args.out.relative_to(ROOT / 'outputs')
    execute(args.out, args.render)
