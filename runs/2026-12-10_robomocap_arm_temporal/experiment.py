"""Filter the captured arm rotations and compare them on the raw clip's timeline."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from egosmplx_pipeline import golden_d_views as display
from egosmplx_pipeline.io import read, sha, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
RUNS = RUN.parent
SOURCE = ROOT / 'outputs/robomocap_v10h_official22_full_20261209'
SOURCE_VIDEO = SOURCE / 'robomocap_v10h_official22_raw.mp4'
SIDE = ('left', 'right')
ARM = [12, 13, 15, 16, 17, 18]  # SMPL-X local collars, shoulders, elbows
LOCKED = [*range(12), 14, 21, 22]
JOINTS = dict(left_shoulder=16, right_shoulder=17, left_elbow=18, right_elbow=19,
              left_wrist=20, right_wrist=21)
SWINGS = ((13, 16), (14, 17), (16, 18), (17, 19), (18, 20), (19, 21))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pose_digest(pose):
    return hashlib.sha256(pose.tobytes()).hexdigest()


def read_track(window, receipt, scores):
    packs, matched = [], []
    assert len(window) == len(receipt) == len(scores)
    for row, proof, score in zip(window, receipt, scores):
        key = row['pair']
        selected = read(SOURCE / 'rows' / f'{key}.json')
        with np.load(SOURCE / 'poses' / f'{key}.npz', allow_pickle=False) as pack:
            packs.append({k: pack[k] for k in ('pose', 'global0', 'betas')})
        assert pose_digest(packs[-1]['pose']) == proof['pose_sha256'] == selected['pose_sha256'] == score['pose_sha256']
        assert row['left_frame'] == proof['frame'] == score['frame']
        assert row['t_s'] == score['timestamp_s']
        assert selected['matched'] == proof['matched_hands'] == score['matched_hands']
        matched.append([s in selected['matched'] for s in SIDE])
    pose, root, beta = (np.stack([p[k] for p in packs]) for k in ('pose', 'global0', 'betas'))
    matched = np.asarray(matched)
    assert not beta.any()
    assert np.array_equal(matched, (pose[:, 19:21] != 0).any(axis=-1))
    return pose, root, beta, matched


def time_kernel(t, sigma):
    delta = np.abs(t[:, None] - t[None, :])
    dt = np.diff(t)
    width = np.r_[dt[0], (dt[:-1] + dt[1:]) / 2, dt[-1]]
    return np.where(delta <= 3 * sigma, np.exp(-.5 * (delta / sigma)**2) * width, 0.)


def normalize(kernel):
    return kernel / kernel.sum(axis=1, keepdims=True)


def track_geometry(pose, roots, layer, rotations):
    # FK gives the same native body joint centers as the mesh layer. Positions
    # remain in left-eye coordinates until transformed on the capture timeline.
    parents = layer.parents.numpy()[:22]
    rest = (layer.J_regressor @ layer.v_template).numpy()[:22]
    orient = rotations(pose, roots, parents)
    xyz = [rest[0] + pose[:, 22]]
    for j, p in enumerate(parents[1:], 1):
        xyz.append(xyz[p] + orient[:, p] @ (rest[j] - rest[p]))
    return np.stack(xyz, axis=1), orient


def stabilize_arm(result, before, raw_xyz, roots, rest, parents, camera, weights, helpers):
    model_rot, rotvec, _, rotations = helpers
    # Use the body fit as a twist prior. Recover only the swing needed to follow
    # the captured segment directions, which do not encode roll around the bone.
    prior = model_rot(before[:, :21])
    for joint, child in SWINGS:
        parent_world = camera @ rotations(result, roots, parents)[:, parents[joint]]
        base = parent_world @ prior[:, joint - 1]
        bone = rest[child] - rest[joint]
        source = (base @ bone) / np.linalg.norm(bone)
        target = raw_xyz[:, child] - raw_xyz[:, joint]
        if weights is not None:
            target = weights @ target
        target /= np.linalg.norm(target, axis=-1, keepdims=True)
        axis = np.cross(source, target)
        sine = np.linalg.norm(axis, axis=-1)
        cosine = (source * target).sum(axis=-1)
        swings = np.arctan2(sine, cosine)[:, None] * axis / np.maximum(sine[:, None], 1e-12)
        for i in np.flatnonzero((sine < 1e-12) & (cosine < 0)):
            normal = np.cross(source[i], np.eye(3)[np.argmin(abs(source[i]))])
            swings[i] = np.pi * normal / np.linalg.norm(normal)
        directed = model_rot(swings) @ base
        result[:, joint - 1] = rotvec(parent_world.swapaxes(-1, -2) @ directed)


def filter_pose(pose, roots, matched, t, sigma, means, parents, camera, helpers, aware,
                stable_arm=None, wrist_final_sigma=None):
    model_rot, rotvec, smooth, rotations = helpers
    kernel = time_kernel(t, sigma)
    weights = normalize(kernel)
    result = pose.copy()
    # Local shoulder/elbow averaging preserves segment lengths and the input
    # torso. Leave the wrist to a separate filter in the stationary world frame.
    if stable_arm is None:
        result[:, ARM] = rotvec(smooth(model_rot(pose[:, ARM]), weights))
    else:
        before, centers, rest, swing_sigma = stable_arm
        swing_weights = normalize(time_kernel(t, swing_sigma)) if swing_sigma else None
        stabilize_arm(result, before, centers, roots, rest, parents, camera, swing_weights, helpers)
    base = camera[:, None] @ rotations(result, roots, parents)
    raw = (camera[:, None] @ rotations(pose, roots, parents))[:, 20:22]
    finger = model_rot(pose[:, 23:] + means)
    for i in range(2):
        indices = slice(i * 15, (i + 1) * 15)
        if aware:
            reliable = kernel * matched[:, i]
            # A row without a nearby match has zero blend and uses its parent.
            observed = reliable.sum(axis=1) > 0
            reliable[~observed] = np.eye(len(t))[~observed]
            wrist_weights = normalize(reliable)
            distance = np.min(np.where(matched[None, :, i], abs(t[:, None] - t), np.inf), axis=1)
            blend = np.clip((.150 - distance) / (.150 - .050), 0., 1.) * observed
            blend = blend**2 * (3. - 2. * blend)
        else:
            wrist_weights, blend = weights, np.ones(len(t))
        wrist_world = smooth(raw[:, i:i + 1], wrist_weights)[:, 0]
        parent = base[:, parents[20 + i]]
        wrist_local = parent.swapaxes(-1, -2) @ wrist_world
        local = rotvec(wrist_local) * blend[:, None]
        if wrist_final_sigma is not None:
            supported = (parent @ model_rot(local))[:, None]
            wrist_world = smooth(supported, normalize(time_kernel(t, wrist_final_sigma)))[:, 0]
            local = rotvec(parent.swapaxes(-1, -2) @ wrist_world)
        result[:, 19 + i] = local
        smoothed_fingers = smooth(finger[:, indices], wrist_weights)
        fallback = model_rot(means[indices])
        finger_delta = rotvec(fallback.swapaxes(-1, -2) @ smoothed_fingers)
        result[:, 23 + indices.start:23 + indices.stop] = (
            rotvec(fallback @ model_rot(blend[:, None, None] * finger_delta)) - means[indices])
    assert np.array_equal(result[:, LOCKED], pose[:, LOCKED])
    return result


def rms(values):
    return float(np.sqrt(np.mean(values**2)))


def p95(values):
    return float(np.percentile(values, 95))


def jitter_mm(points, t):
    fraction = (np.diff(t)[:-1] / (t[2:] - t[:-2]))[:, None, None]
    interp = points[:-2] + fraction * (points[2:] - points[:-2])
    return np.linalg.norm(points[1:-1] - interp, axis=-1) * 1000.


def summarize(joints, world, reference, official_orient, t, angle, matched, raw=None):
    arm = list(JOINTS.values())
    relative = joints[:, arm] - joints[:, :1]
    official = reference[:, arm] - reference[:, :1]
    spikes = jitter_mm(relative, t)
    angular_steps = angle(world[:-1, arm], world[1:, arm])
    angular_error = angle(official_orient[:, arm], world[:, arm])
    segments = joints[:, [c for _, c in SWINGS]] - joints[:, [p for p, _ in SWINGS]]
    unit = segments / np.linalg.norm(segments, axis=-1, keepdims=True)
    swing_steps = np.rad2deg(np.arccos(np.clip((unit[:-1] * unit[1:]).sum(axis=-1), -1., 1.)))
    displacement = np.linalg.norm(joints[:, arm] - reference[:, arm], axis=-1) * 1000.
    span = np.linalg.norm(np.percentile(relative, 95, axis=0) - np.percentile(relative, 5, axis=0), axis=1)
    baseline_span = np.linalg.norm(np.percentile(official, 95, axis=0) - np.percentile(official, 5, axis=0), axis=1)
    numbers = {}
    for i, key in enumerate(JOINTS):
        data = dict(jitter_rms_mm=rms(spikes[:, i]), jitter_p95_mm=p95(spikes[:, i]),
                    rotation_step_p95_deg=p95(angular_steps[:, i]),
                    rotation_step_max_deg=float(angular_steps[:, i].max()),
                    official_rotation_error_median_deg=float(np.median(angular_error[:, i])),
                    incoming_bone_direction_step_p95_deg=p95(swing_steps[:, i]),
                    official_center_mean_mm=float(displacement[:, i].mean()),
                    relative_range_mm=float(1000 * span[i]),
                    official_relative_range_mm=float(1000 * baseline_span[i]))
        if raw is not None:
            drift = np.linalg.norm(joints[:, arm[i]] - raw[:, arm[i]], axis=1) * 1000.
            data.update(raw_center_drift_p95_mm=p95(drift), raw_center_drift_max_mm=float(drift.max()))
        if i >= 4:
            mask = matched[:, i - 4]
            change = mask[1:] != mask[:-1]
            data.update(wilor_matched_frames=int(mask.sum()), match_transitions=int(change.sum()),
                        wrist_rotation_step_p95_at_match_transition_deg=p95(angular_steps[change, i]),
                        wrist_rotation_step_p95_on_consecutive_matches_deg=p95(angular_steps[mask[1:] & mask[:-1], i]))
        numbers[key] = data
    return numbers, dict(jitter_mm=spikes.tolist(), rotation_step_deg=angular_steps.tolist(),
                         official_rotation_error_deg=angular_error.tolist(),
                         incoming_bone_direction_step_deg=swing_steps.tolist(),
                         official_center_error_mm=displacement.tolist())


def render(out, mesh, faces, cameras, receipt, rows, encoder, bins, ticks, end):
    basis, origin = np.asarray(receipt['basis']), np.asarray(receipt['origin'])
    scale = receipt['display_scale_px_per_m']
    meshes = [(v @ c[:3, :3].T + c[:3, 3]) @ basis - origin for v, c in zip(mesh, cameras)]
    for name in ('frames', 'comparison'):
        (out / name).mkdir()
    smooth_paths, compare_paths = [], []
    options = [cv2.IMWRITE_JPEG_QUALITY, 94]
    minimum_border = np.inf
    for row, vertices in zip(rows, meshes):
        panels = []
        for label, direction in [('Front', np.eye(3)), ('Side', display.SIDE)]:
            view = vertices @ direction
            pixels = display.project(view, scale)
            minimum_border = min(minimum_border, pixels.min(), ([display.W, display.H] - pixels).min())
            image = display.panel(view, faces, scale)
            header = np.full((34, display.W, 3), 42, np.uint8)
            cv2.putText(header, f'Arm temporal / {label}', (15, 23), cv2.FONT_HERSHEY_SIMPLEX,
                        .55, (246,) * 3, 1, cv2.LINE_AA)
            panels.append(np.vstack((header, image)))
        name = f"{row['pair']}.jpg"
        smoothed = np.hstack(panels)
        original = cv2.imread(str(SOURCE / 'frames' / name))
        assert original is not None and original.shape == smoothed.shape
        smooth_path, compare_path = out / 'frames' / name, out / 'comparison' / name
        assert cv2.imwrite(str(smooth_path), smoothed, options)
        assert cv2.imwrite(str(compare_path), np.vstack((original, smoothed)), options)
        smooth_paths.append(smooth_path)
        compare_paths.append(compare_path)
    encoder.OUT = out
    videos = {label: encoder.encode(bins, f'robomocap_v10h_official22_{label}', paths, ticks, end)
              for label, paths in [('arm_temporal', smooth_paths), ('before_after', compare_paths)]}
    return videos, float(minimum_border)


def execute(out, selected, render_video):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    sys.path.insert(0, str(RUNS / '2026-12-09_robomocap_silhouette_diagnosis'))
    import audit_robo as audit

    comparison = load('wrist_audit', RUNS / '2026-12-10_robomocap_22_wrist_orientation/compare.py')
    old = audit.torso.old
    model, _ = audit.src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    parents = layer.parents.numpy()[:22]
    assert parents[20:].tolist() == [18, 19] and not layer.use_pca
    means = layer.pose_mean.numpy().reshape(-1, 3)
    assert means.shape == (55, 3) and not means[:25].any()
    helpers = old.model_rot, old.rotvec, old.smooth_rotations, comparison.rotations

    encoder = load('clip_encoder', RUNS / '2026-12-02_video003_v8h_temporal/encode.py')
    bins = Path(read(ROOT / 'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    receipt = read(SOURCE / 'render_verification.json')
    assert sha(SOURCE_VIDEO) == receipt['video']['sha256'] and not receipt['temporal_smoothing']
    video = encoder.probe(bins, SOURCE_VIDEO)
    ticks = np.array([r['pts'] for r in video['frames']])
    end = video['streams'][0]['duration_ts']
    assert video['streams'] == [receipt['video']['stream']]
    window = read(SOURCE / 'window.json')
    rows = window['pairs']
    scores_path = SOURCE / 'comparison.json'
    scores = read(scores_path)['rows']
    pose, root, beta, matched = read_track(rows, receipt['frames'], scores)
    times = np.asarray([r['t_s'] for r in rows])
    t = times - times[0]
    assert np.array_equal(np.rint(t * 60000).astype(int), ticks) and (np.diff(t) > 0).all()
    t = ticks / 60000.
    frame_ids = [r['left_frame'] for r in rows]
    session = audit.WORK / window['session']
    cameras_path = session / 'cameras/poses.npz'
    assert sha(cameras_path) == receipt['inputs']['camera_pose_sha256']
    with np.load(cameras_path, allow_pickle=False) as data:
        cameras = data['T_world_left_eye'][frame_ids].astype(float)
    camera = cameras[:, :3, :3]
    *_, reference, official_root, official_pose, _, official_source = audit.official_reference(scores, frame_ids)
    assert official_source['motion_sha256'] == receipt['inputs']['reference_motion_sha256']
    official_orient = comparison.rotations(
        np.pad(official_pose.reshape(-1, 21, 3), ((0, 0), (0, 2), (0, 0))), official_root, parents)
    # Use the published wrist frame, as in the preceding wrist audit.
    official_wrist_path = comparison.OFFICIAL
    with np.load(official_wrist_path, allow_pickle=False) as data:
        assert data['wrist_names'].tolist() == ['left_wrist', 'right_wrist']
        indices = [row['reference_index'] for row in scores]
        official_orient[:, 20:22] = data['T_world_wrist'][indices, :, :3, :3]
    # The archive's official joint centers and camera poses already share world coordinates.
    reference_motion = summarize(
        reference, official_orient, reference, official_orient, t, comparison.angle, matched)[0]

    def geometry(params):
        xyz, rot = track_geometry(params, root, layer, comparison.rotations)
        viewed = xyz @ camera.swapaxes(-1, -2) + cameras[:, None, :3, 3]
        return xyz, viewed, camera[:, None] @ rot

    raw_xyz, raw_world, _ = geometry(pose)
    before, before_root, body_hashes = comparison.body_only([r['pair'] for r in rows])
    rest = (layer.J_regressor @ layer.v_template).numpy()[:22]
    candidates = {'raw': pose}
    settings = {'gaussian_60ms': (.060, False), 'aware_45ms': (.045, True),
                'aware_60ms': (.060, True), 'aware_85ms': (.085, True)}
    for label, (sigma, aware) in settings.items():
        candidates[label] = filter_pose(pose, root, matched, t, sigma, means[25:], parents, camera, helpers, aware)
    stable_settings = {'stable_exact': (0., .060, .045), 'stable_35ms': (.035, .060, .045),
                       'stable_45ms': (.045, .060, .045), 'stable_60ms': (.060, .060, .045),
                       'stable_35ms_wrist_90ms': (.035, .090, .065)}
    for label, (swing_sigma, wrist_sigma, final_sigma) in stable_settings.items():
        candidates[label] = filter_pose(
            pose, root, matched, t, wrist_sigma, means[25:], parents, camera, helpers, True,
            stable_arm=(before, raw_world, rest, swing_sigma), wrist_final_sigma=final_sigma)
    exact_xyz, _, _ = geometry(candidates['stable_exact'])
    exact_error = float(np.max(np.abs(exact_xyz - raw_xyz)))
    assert exact_error < 2e-6
    summary, details = {}, {}
    for label, params in candidates.items():
        _, joints, orientation = geometry(params)
        summary[label], details[label] = summarize(
            joints, orientation, reference, official_orient, t, comparison.angle,
            matched, None if label == 'raw' else raw_world)
    xyz, rot = track_geometry(before, before_root, layer, comparison.rotations)
    summary['body_before_arm_hand'], details['body_before_arm_hand'] = summarize(
        xyz @ camera.swapaxes(-1, -2) + cameras[:, None, :3, 3],
        camera[:, None] @ rot, reference, official_orient, t, comparison.angle, matched)
    summary['official'] = reference_motion
    preceding = read(RUNS / '2026-12-10_robomocap_22_wrist_orientation/evidence/verification.json')
    assert sha(official_wrist_path) == preceding['official_motion_sha256']
    prior_angles = np.asarray([row['video22_vs_official'] for row in preceding['frames']]).reshape(-1, 2)
    current_angles = np.asarray(details['raw']['official_rotation_error_deg'])[:, -2:]
    official_wrist_check = float(np.max(np.abs(prior_angles - current_angles)))
    assert official_wrist_check < .001
    videos = {}
    geometry_error, pixel_border = None, None
    if render_video:
        refined = candidates[selected]
        xyz, _, _ = geometry(refined)
        vertices = []
        geometry_error = 0.
        for i, (r, b) in enumerate(zip(root, beta)):
            pack = dict(global0=r, betas=b)
            v, j = audit.src.mesh(layer, refined[i], pack)
            _, original_joints = audit.src.mesh(layer, pose[i], pack)
            error = max(np.abs(j[:22] - xyz[i]).max(), np.abs(original_joints[:22] - raw_xyz[i]).max())
            geometry_error = max(geometry_error, float(error))
            vertices.append(v)
        assert geometry_error < 2e-6
        videos, pixel_border = render(out, vertices, np.asarray(layer.faces, np.int32), cameras,
                                      receipt, rows, encoder, bins, ticks, end)
        track_path = out / 'arm_temporal_pose.npz'
        np.savez_compressed(track_path, pose=refined, global0=root, betas=beta, frame_ids=frame_ids, pts=ticks)
        videos['pose'] = dict(path=str(track_path.relative_to(ROOT)), sha256=sha(track_path),
                               per_frame_sha256=[pose_digest(p) for p in refined])
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip())
    proof = dict(exit_status=0, execution_head=revision, worktree_dirty=dirty, script_sha256=sha(Path(__file__)),
                 source_video=receipt['video'], source_manifest_sha256=sha(SOURCE / 'render_verification.json'),
                 source_scores_sha256=sha(scores_path), source_window_sha256=sha(SOURCE / 'window.json'),
                 source_pose_sha256=[r['pose_sha256'] for r in receipt['frames']], body_hashes=body_hashes,
                 official_source=official_source, official_wrist_sha256=sha(official_wrist_path),
                 official_wrist_prior_audit_max_delta_deg=official_wrist_check,
                 source_match_by_frame=matched.tolist(),
                 frame_ids=frame_ids, pts_ticks=ticks.tolist(), duration_s=float(end / 60000),
                 joint_order=list(JOINTS), parameters=dict(rotvec_average_sigma_and_confidence=settings,
                     swing_wrist_and_final_wrist_sigma_s=stable_settings,
                     taper_secs=[.050, .150]),
                 selected=selected, summary=summary, per_frame=details, videos=videos,
                 floor_basis=receipt['basis'], floor_origin=receipt['origin'],
                 scale_px_per_m=receipt['display_scale_px_per_m'], border_px=pixel_border,
                 fk_mesh_max_difference_m=geometry_error, stable_exact_max_center_difference_m=exact_error)
    write(out / ('verification.json' if render_video else 'analysis.json'), proof)
    print(f"Checked {len(rows)} frames. Mode: {'render' if render_video else 'analysis'}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--render', choices=('stable_exact', 'stable_35ms', 'stable_45ms', 'stable_60ms',
                                             'stable_35ms_wrist_90ms'))
    args = parser.parse_args()
    out = args.out.resolve()
    out.relative_to(ROOT / 'outputs')
    execute(out, args.render, args.render is not None)
