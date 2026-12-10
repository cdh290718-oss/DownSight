"""Guide the archived wrist motion prior with calibrated stereo palm observations."""
import importlib.util
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import torch

from egosmplx_pipeline import golden_d_views as view
from egosmplx_pipeline.io import read, sha, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT / 'outputs/robomocap_stereo_wrist_flow_20261210'
FLOW_RUN = RUN.parent / '2026-12-10_robomocap_wrist_flow'
FLOW_OUT = ROOT / 'outputs/robomocap_wrist_flow_20261210'
SIDES = ('left', 'right')
TRAIN = [0, 1, 2, 4]
HELD = 3


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def palm_basis(p):
    along = unit(p[2] - p[0])
    across = p[1] - p[4]
    across = unit(across - along * (along @ across))
    return np.column_stack((across, along, np.cross(across, along)))


def camera_arrays(camera):
    return np.array(camera['official_opencv_fisheye_K']), np.array(camera['official_opencv_fisheye_D'])


def project(points, transforms, cameras):
    result = []
    for transform, (k, d) in zip(transforms, cameras):
        xyz = points @ transform[:3, :3].T + transform[:3, 3]
        if (xyz[:, 2] <= 0).any():
            return np.full((2, len(points), 2), 10000.)
        pos, _ = cv2.fisheye.projectPoints(xyz.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), k, d)
        result.append(pos.reshape(-1, 2))
    return np.stack(result)


def geometry(one, template, transforms, cameras, wrist, inherited):
    rays = np.array([one[s]['rays'] for s in SIDES])
    markers = np.array([one[s]['points'] for s in SIDES])
    if (rays[..., 2] <= 0).any():
        return None, dict(rejected='behind an eye')
    plane = rays[..., :2] / rays[..., 2:3]
    tri = cv2.triangulatePoints(transforms[0, :3], transforms[1, :3], plane[0].T, plane[1].T).T
    if (abs(tri[:, 3]) < 1e-9).any():
        return None, dict(rejected='degenerate rays')
    tri = tri[:, :3] / tri[:, 3:]
    to_left = rays[1] @ transforms[1, :3, :3]
    cos = np.einsum('ij,ij->i', rays[0], to_left) / (np.linalg.norm(rays[0], axis=1) * np.linalg.norm(to_left, axis=1))
    parallax = float(np.rad2deg(np.arccos(np.clip(cos, -1, 1))).min())
    tri_px = np.linalg.norm(project(tri, transforms, cameras) - markers, axis=2)
    if parallax < 2.5 or tri_px[:, TRAIN].max() > 12.:
        return None, dict(rejected='epipolar inconsistency', parallax_deg=parallax,
                          triangulation_max_px=float(tri_px[:, TRAIN].max()))
    initial = palm_basis(tri) @ palm_basis(template).T
    if np.linalg.det(initial) < .99:
        return None, dict(rejected='degenerate palm', parallax_deg=parallax)

    def evaluate(x):
        rot = Rotation.from_rotvec(x[:3]).as_matrix()
        return project((template * x[6]) @ rot.T + x[3:6], transforms, cameras) - markers

    def residual(x):
        return np.r_[evaluate(x)[:, TRAIN].ravel(), (x[6] - 1.) * 8]

    x0 = np.r_[Rotation.from_matrix(initial).as_rotvec(), tri[0], 1.]
    fit = least_squares(residual, x0, bounds=(np.r_[np.full(6, -np.inf), .60], np.r_[np.full(6, np.inf), 1.40]),
                        loss='soft_l1', f_scale=5., max_nfev=120)
    train_px, held_px = (float(np.linalg.norm(evaluate(fit.x)[:, subset], axis=2).mean())
                         for subset in (TRAIN, [HELD]))
    delta_mm = float(np.linalg.norm(fit.x[3:6] - wrist) * 1000)
    baseline = fit.x.copy()
    baseline[:3] = Rotation.from_matrix(inherited).as_rotvec()
    start_px = float(np.linalg.norm(evaluate(baseline)[:, TRAIN], axis=2).mean())
    info = dict(parallax_deg=parallax, triangulation_max_px=float(tri_px[:, TRAIN].max()),
                fit_px=train_px, omitted_ring_px=held_px, baseline_px=start_px,
                center_gap_mm=delta_mm, scale=float(fit.x[6]))
    if train_px > 9. or held_px > 18. or delta_mm > 160. or start_px - train_px < 3.:
        return None, dict(info, rejected='shared palm consistency or fit gain')
    return Rotation.from_rotvec(fit.x[:3]).as_matrix(), dict(info, accepted=True)


def propose(pose, root, rest, parents, target, selected, preserved, model, previous, wrist):
    flow = previous.flow
    local = flow.matrices(pose[:, :21])
    palm, directions = flow.arm_motion(local, parents, rest)
    chest = wrist.rotations(pose, root, parents)[:, 9:10]
    in_chest = chest.swapaxes(-1, -2) @ target
    correction = flow.vectors(palm.swapaxes(-1, -2) @ in_chest)
    length = np.linalg.norm(correction, axis=-1)
    factor = np.minimum(1., np.deg2rad(30.) / np.maximum(length, 1e-9))
    modified = palm.copy()
    modified[selected] = (palm @ flow.matrices(factor[..., None] * correction))[selected]
    known = selected | preserved
    refs, features = zip(*[flow.condition(modified[:, side], known[:, side], directions[:, side], side)
                           for side in range(2)])
    reference = np.stack(refs, axis=1)
    noise = flow.sample(model, np.stack(features), torch.device('cpu')).transpose(1, 0, 2)
    envelope = np.column_stack([previous.anchor_envelope(mask) for mask in preserved.T])
    envelope[selected] = 1.
    output = {}
    for label, result in (('stereo_slerp', reference), ('stereo_flow', reference @ flow.matrices(noise))):
        delta = flow.vectors(palm.swapaxes(-1, -2) @ result)
        magnitude = np.linalg.norm(delta, axis=-1)
        maximum = np.minimum(1., np.deg2rad(previous.CORRECTION_LIMIT) / np.maximum(magnitude, 1e-9))
        output[label] = delta * maximum[..., None] * envelope[..., None]
        output[label][preserved] = 0.
    return output


def encode(meshes, cameras, frames, ticks, receipt, encoder, faces):
    image_dir = OUT / 'frames'
    image_dir.mkdir(exist_ok=True)
    basis, origin = np.array(receipt['basis']), np.array(receipt['origin'])
    scale = receipt['display_scale_px_per_m']
    images = []
    for v, transform, frame in zip(meshes, cameras, frames):
        placed = (v @ transform[:3, :3].T + transform[:3, 3]) @ basis - origin
        panels = []
        for label, rotation in (('Front', np.eye(3)), ('Side', view.SIDE)):
            bar = np.full((34, view.W, 3), 42, np.uint8)
            cv2.putText(bar, f'Stereo-guided wrist flow | {label}', (15, 23), cv2.FONT_HERSHEY_SIMPLEX,
                        .55, (246,) * 3, 1, cv2.LINE_AA)
            panels.append(np.vstack((bar, view.panel(placed @ rotation, faces, scale))))
        old = cv2.imread(str(FLOW_OUT / 'frames' / f'robo{frame:04d}.jpg'))
        new = np.hstack(panels)
        assert old is not None and old.shape == new.shape
        destination = image_dir / f'robo{frame:04d}.jpg'
        assert cv2.imwrite(str(destination), np.vstack((old, new)), [cv2.IMWRITE_JPEG_QUALITY, 94])
        images.append(destination)
    bins = Path(read(ROOT / 'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    encoder.OUT = OUT
    return encoder.encode(bins, 'robomocap_stereo_wrist_flow_comparison', images, ticks,
                          receipt['video']['stream']['duration_ts'])


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    sys.path.insert(0, str(FLOW_RUN))
    previous = load('wrist_flow_experiment', FLOW_RUN / 'experiment.py')
    prior, wrist, encoder = previous.load_previous()
    sys.path.insert(0, str(RUN.parent / '2026-12-09_robomocap_silhouette_diagnosis'))
    import audit_robo as audit
    receipt = read(prior.SOURCE / 'render_verification.json')
    assert receipt['video']['sha256'] == sha(prior.SOURCE_VIDEO)
    window = read(prior.SOURCE / 'window.json')
    rows = window['pairs']
    keys = [row['pair'] for row in rows]
    frames = [row['left_frame'] for row in rows]
    baseline = previous.BASELINE / 'wrist_preserving_pose.npz'
    flow_receipt = read(FLOW_OUT / 'verification.json')
    assert sha(baseline) == flow_receipt['previous_pose_sha256']
    with np.load(baseline, allow_pickle=False) as data:
        pose, root, beta, ticks = (data[name] for name in ('pose', 'global0', 'betas', 'pts'))
        assert data['frame_ids'].tolist() == frames == flow_receipt['frames']
        assert ticks.tolist() == flow_receipt['ticks']
    model = previous.flow.Velocity()
    checkpoint = FLOW_OUT / 'wrist_flow.pt'
    assert sha(checkpoint) == flow_receipt['train']['checkpoint_sha256']
    model.load_state_dict(torch.load(checkpoint, map_location='cpu'))
    anchor = np.array(flow_receipt['anchors'])
    rest, parents = previous.rest_skeleton()
    world = wrist.rotations(pose, root, parents)[:, 20:22]
    body_model, _ = audit.src.v3.ref.common.setup_model()
    layer = body_model.layer['neutral'].eval()
    faces = np.asarray(layer.faces, np.int32)
    means = layer.pose_mean.detach().numpy().reshape(-1, 3)[25:]
    relaxed = np.zeros((53, 3), dtype=np.float32)
    relaxed[23:] = -means
    _, j_rest = audit.src.mesh(layer, relaxed, dict(global0=np.zeros(3), betas=np.zeros(10)))
    packs = [dict(global0=g, betas=b) for g, b in zip(root, beta)]
    joint_frames = np.stack([audit.src.mesh(layer, p, pack)[1][:22] for p, pack in zip(pose, packs)])
    cameras = [camera_arrays(read(prior.SOURCE / f'camera_{side}.json')) for side in SIDES]
    prepared = {r['pair']: np.array([r['inputs']['views'][s]['camera']['left_to_view'] for s in SIDES])
                for path in (prior.SOURCE / 'body').glob('*/prepared.json') for r in read(path)['items']}
    observations_file = OUT / 'observations.json'
    observations = read(observations_file)
    targets = world.copy()
    selected = np.zeros_like(anchor)
    details = []
    for i, key in enumerate(keys):
        for side, raw in observations['data'].get(key, {}).items():
            s = SIDES.index(side)
            palm_ids = audit.src.HAND_JOINTS[s, observations['joint_indices']]
            template = j_rest[palm_ids] - j_rest[palm_ids[:1]]
            target, stats = geometry(raw, template, prepared[key], cameras, joint_frames[i, 20 + s], world[i, s])
            details.append(dict(frame=frames[i], side=side, prior_anchor=bool(anchor[i, s]), **stats))
            if target is not None:
                targets[i, s] = target
                selected[i, s] = True
    assert len(details) == observations['count']
    print(f'{int(selected.sum())} of {len(details)} stereo palm matches passed geometry checks.', flush=True)
    write(OUT / 'geometry.json', details)
    if not selected.any():
        raise ValueError('The current dual-eye observations provide no stable stereo palm anchors.')
    preserved = anchor & ~selected
    candidates = propose(pose, root, rest, parents, targets, selected, preserved, model, previous, wrist)
    widths = np.array(read(previous.BASELINE / 'verification.json')['per_frame']['roll_balance']['wrist_width_mm'])
    floor = np.array(flow_receipt['guard_floor_mm'])
    w = layer.lbs_weights.numpy()
    forearms = [faces[w[faces][:, :, [18 + i, 20 + i]].sum(axis=2).mean(axis=1) >= .65] for i in range(2)]
    tracks = {}
    for name, offset in candidates.items():
        corrected, mesh, joints, sizes, gains = previous.guard_pose(
            pose, offset, packs, layer, forearms, audit.wrist_width, audit.src.mesh, widths, floor)
        np.testing.assert_allclose(joints[:, :22], joint_frames, atol=1e-6, rtol=0)
        assert np.array_equal(corrected[:, 19:21][preserved], pose[:, 19:21][preserved])
        assert np.array_equal(corrected[:, :19], pose[:, :19]) and np.array_equal(corrected[:, 21:], pose[:, 21:])
        tracks[name] = (corrected, mesh, sizes, gains)
    track_file = OUT / 'stereo_wrist_flow_pose.npz'
    np.savez_compressed(track_file, pose=tracks['stereo_flow'][0], global0=root, betas=beta, pts=ticks, frame_ids=frames)
    print('Saved stereo-guided poses before reading official wrists for evaluation.', flush=True)
    cameras_file = audit.WORK / window['session'] / 'cameras/poses.npz'
    with np.load(cameras_file, allow_pickle=False) as stored:
        cam_to_world = stored['T_world_left_eye'][frames].astype(float)
    scores = read(prior.SOURCE / 'comparison.json')['rows']
    ids = [r['reference_index'] for r in scores]
    assert sha(wrist.OFFICIAL) == flow_receipt['official_wrist_sha256']
    with np.load(wrist.OFFICIAL, allow_pickle=False) as official:
        reference = official['T_world_wrist'][ids, :, :3, :3]
    errors = {name: np.array(flow_receipt['per_frame'][name]['error_deg'])
              for name in ('twist_balance', 'interpolation', 'flow')}
    widths_by_method = {name: flow_receipt['summary'][name]['width_p05_mm'] for name in errors}
    for name, (corrected, mesh, sizes, gains) in tracks.items():
        direction = wrist.rotations(corrected, root, parents)[:, 20:22]
        errors[name] = wrist.angle(cam_to_world[:, None, :3, :3] @ direction, reference)
        widths_by_method[name] = np.percentile(sizes, 5, axis=0).tolist()
    measures = {}
    missing = ~np.array(flow_receipt['matched'])
    for region, mask in (('all', np.ones_like(selected)), ('stereo', selected),
                         ('wilor_missing', missing), ('prior_low_confidence', ~anchor)):
        measures[region] = dict(samples=int(mask.sum()), by_method={
            name: dict(mean_deg=float(values[mask].mean()), median_deg=float(np.median(values[mask])))
            for name, values in errors.items()})
    video = encode(tracks['stereo_flow'][1], cam_to_world, frames, ticks, receipt, encoder, faces)
    data = dict(video=video, source_video=receipt['video'], weights_sha256=sha(checkpoint),
                observations_sha256=sha(observations_file), output_pose_sha256=sha(track_file),
                camera_sha256=sha(cameras_file), official_sha256=flow_receipt['official_wrist_sha256'],
                frames=frames, stereo_candidates=details, stereo_accepted_count=int(selected.sum()),
                stereo_accepted_per_hand=selected.sum(axis=0).tolist(),
                fixed_prior_anchors=int(preserved.sum()), centers_preserved=True, fingers_preserved=True,
                summaries=measures, width_p05_mm=widths_by_method,
                errors_deg={name: v.tolist() for name, v in errors.items()}, exit_status=0)
    write(OUT / 'verification.json', data)
    print(measures, flush=True)


if __name__ == '__main__':
    main()
