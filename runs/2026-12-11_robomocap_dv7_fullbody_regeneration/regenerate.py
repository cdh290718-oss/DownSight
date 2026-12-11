"""Regenerate the DV7 pose sequence with a calibrated stereo motion prior."""
import argparse
import importlib.util
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import smplx
import torch

from egosmplx_pipeline import golden_d_views as view
from egosmplx_pipeline.io import read, sha, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUTS = ROOT / 'outputs'
SOURCE = OUTS / 'robomocap_dv7_fitted_shape_pose_20261211'
ARCHIVE = OUTS / 'robomocap_v10h_official22_full_20261209'
WEIGHTS = OUTS / 'robomocap_stereo_fullbody_flow_20261211'
MODEL = ROOT.parent / 'EgoSMPLX/common/utils/human_model_files/smplx/SMPLX_NEUTRAL.npz'
STEREO_RUN = RUN.parent / '2026-12-11_robomocap_stereo_fullbody_flow'
STEPS = 150
HEAD_CHAIN = (0, 3, 6, 9, 12, 15)
ARM = [13, 14, 16, 17, 18, 19, 20, 21]
LEG = [1, 2, 4, 5, 7, 8, 10, 11]
TORSO = [0, 3, 6, 9, 12, 13, 14]
sys.path.insert(0, str(STEREO_RUN))
from clip import infer, prior, StereoVelocity


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fit = load('regen_geometry', RUN.parent / '2026-12-11_robomocap_v7_fullbody_refine/refine.py')
past = load('regen_previous', RUN.parent / '2026-12-11_robomocap_fullbody_flow/clip.py')
dv7_source_run = RUN.parent / '2026-12-11_robomocap_dv7_fitted_shape_pose'
sys.path.insert(0, str(dv7_source_run))
render_source = load('regen_previous_dv7', dv7_source_run / 'fit_video.py')
sys.path.pop(0)
tensor = fit.tensor


def observations(rows, proof):
    detection_path = SOURCE / 'detections.json'
    assert sha(detection_path) == proof['input']['detection_sha256']
    detected = read(detection_path)
    ids = [item['smplx_id'] for item in detected['mapping']]
    assert set(ids) == set(range(22)) - {15}
    n = len(rows)
    scores = np.zeros((n, 2, 22))
    valid = np.zeros_like(scores, dtype=bool)
    xy = np.zeros((n, 2, 22, 2))
    prepared = read(SOURCE / 'inputs.json')
    for i, row in enumerate(rows):
        for k, eye in enumerate(('left', 'right')):
            report = detected['observations'][row['pair']][eye]
            assert report['image_sha256'] == prepared['images_sha256'][row['pair']][k]
            xy[i, k, ids] = report['xy']
            scores[i, k, ids] = report['score']
            valid[i, k, ids] = report['in_frame']
    valid &= scores >= prepared['threshold']
    camera_paths = [ARCHIVE / f'camera_{eye}.json' for eye in ('left', 'right')]
    assert list(map(sha, camera_paths)) == prepared['camera_sha256']
    calibrations = [read(path) for path in camera_paths]
    matrices = np.stack([[np.eye(4), np.array(row['left_to_right'])] for row in rows])
    return xy, valid, scores, matrices, calibrations


def world_inputs(rows, proof, rest):
    keys = [r['pair'] for r in rows]
    ids = [r['left_frame'] for r in rows]
    assert ids == proof['frame_ids']
    params, shards = render_source.body_track(SOURCE, keys)
    assert shards == proof['body_fit_shards']
    body, root, delta, translation = params
    camera_path = ARCHIVE / read(ARCHIVE / 'window.json')['session'] / 'cameras/poses.npz'
    assert sha(camera_path) == proof['camera_pose_sha256']
    with np.load(camera_path, allow_pickle=False) as source:
        cameras = source['T_world_left_eye'][ids].astype(float)
    rw, tw = cameras[:, :3, :3], cameras[:, :3, 3]
    root_rot = rw @ prior.matrix(delta) @ prior.matrix(root)
    rotations = np.concatenate((root_rot[:, None], prior.matrix(body)), axis=1)
    pelvis = (rw @ (rest[0] + translation)[..., None])[..., 0] + tw
    left_rot = rw.swapaxes(-1, -2)
    left_shift = -(left_rot @ tw[..., None])[..., 0]
    return rotations, pelvis, rw, tw, left_rot, left_shift


def targets(xy, valid, extrinsics, calibration, rw, tw, rest, parents):
    points, visible = past.triangulate(xy, valid, extrinsics, calibration)
    pixel = fit.project(tensor(points), tensor(extrinsics), calibration).numpy()
    right_depth = (points @ extrinsics[:, 1, :3, :3].swapaxes(-1, -2)
                   + extrinsics[:, 1, None, :3, 3])[..., 2]
    visible &= (points[..., 2] > .12) & (points[..., 2] < 4)
    visible &= (right_depth > .12) & (right_depth < 4)
    visible &= (np.linalg.norm(pixel - xy, axis=-1) < 18).all(axis=1)
    world = points @ rw.swapaxes(-1, -2) + tw[:, None]
    lengths = np.linalg.norm(world[:, 1:] - world[:, parents[1:]], axis=-1)
    fit_lengths = np.linalg.norm(rest[1:] - rest[parents[1:]], axis=-1)
    good = visible[:, 1:] & visible[:, parents[1:]] & (lengths > .06)
    ratio = np.clip(np.median((fit_lengths / np.maximum(lengths, .01))[good]), .85, 1.15)
    pelvis_ok = visible[:, 0]
    assert pelvis_ok.sum() >= 2
    ids = np.arange(len(world))
    origin = np.column_stack([np.interp(ids, ids[pelvis_ok], p[pelvis_ok]) for p in world[:, 0].T])
    world = (world - origin[:, None]) * ratio + origin[:, None]
    return world, visible, float(ratio)


def interpolate(rotation, pelvis, timestamps, hide):
    keep = ~hide
    assert keep[0] and keep[-1] and keep.sum() > 3
    clock = timestamps[keep]
    # Interpolate only intact frames. Inputs for hidden rows can contain NaN.
    angles = [Slerp(clock, Rotation.from_matrix(joint[keep]))(timestamps).as_matrix()
              for joint in rotation.swapaxes(0, 1)]
    motion = np.stack(angles, axis=1)
    motion[keep] = rotation[keep]
    origin = np.column_stack([np.interp(timestamps, clock, p[keep]) for p in pelvis.T])
    return motion, origin


def seeds(model, rotation, pelvis, time, context):
    ids = np.arange(len(rotation))
    motion, with_flow = rotation.copy(), rotation.copy()
    positions, flow_positions = pelvis.copy(), pelvis.copy()
    folds = []
    full_residual = np.zeros((len(time), prior.CHANNELS, 3))
    for phase in range(2):
        hide = (((ids - 1) // 4) % 2 == phase) & (ids > 0) & (ids < len(time) - 1)
        pose, xyz = interpolate(rotation, pelvis, time, hide)
        erased_pose, erased_pelvis = rotation.copy(), pelvis.copy()
        erased_pose[hide], erased_pelvis[hide] = np.nan, np.nan
        erased = interpolate(erased_pose, erased_pelvis, time, hide)
        assert np.array_equal(erased[0], pose) and np.array_equal(erased[1], xyz)
        observed, visible, xy, valid, camera_rot, camera_pos, intr, dist = context
        active = np.broadcast_to(hide[:, None], (len(hide), prior.CHANNELS)).copy()
        active[:, 15] = False
        delta = infer(model, pose[:, :prior.ROTATIONS], xyz, observed, visible, active,
                      xy, valid, camera_rot, camera_pos, intr, dist, True)
        # Use the learned proposal softly. A stereo solve follows.
        delta *= .42
        full_residual[hide] = delta[hide]
        motion[hide, :prior.ROTATIONS] = pose[hide, :prior.ROTATIONS]
        positions[hide] = xyz[hide]
        with_flow[hide, :prior.ROTATIONS] = (
            pose[hide, :prior.ROTATIONS] @ prior.matrix(delta[hide, :prior.ROTATIONS]))
        flow_positions[hide] = xyz[hide] + delta[hide, -1] * prior.METRES_PER_UNIT
        folds.append(np.flatnonzero(hide).tolist())
    assert sorted(sum(folds, [])) == ids[1:-1].tolist()
    return (motion, positions), (with_flow, flow_positions), full_residual, folds


def head_controls(rotations):
    parent = rotations[:, 0]
    for idx in HEAD_CHAIN[1:-1]:
        parent = parent @ rotations[:, idx]
    return parent, parent @ rotations[:, 15]


def restore_head(pose, original, locked_head):
    parent, _ = head_controls(pose)
    head = parent.transpose(-1, -2) @ locked_head
    # Preserve wrist orientations and original end frames.
    all_body = torch.cat((pose[:, :15], head[:, None], pose[:, 16:20], original[:, 20:]), dim=1)
    return torch.cat((original[:1], all_body[1:-1], original[-1:]))


def temporal_velocity(x, time):
    intervals = ((time[1:] - time[:-1]) * 30).reshape((-1,) + (1,) * (x.ndim - 1))
    return (x[1:] - x[:-1]) / intervals


def step_limit(x, max_step):
    magnitude = torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-8)
    return x * (max_step * torch.tanh(magnitude / max_step) / magnitude)


def solve(rig, original, origin, initial, initial_xyz, common, time):
    xy, valid, scores, extrinsics, calibration, left_rot, left_shift = common
    source, positions = tensor(original), tensor(origin)
    base, xyz = tensor(initial), tensor(initial_xyz)
    head = head_controls(source)[1].detach()
    reference_joints = rig.forward(source, positions - rig.rest[0]).detach()
    offsets = torch.zeros((len(base), prior.ROTATIONS, 3), requires_grad=True)
    shift = torch.zeros_like(positions, requires_grad=True)
    optimizer = torch.optim.Adam([dict(params=[offsets], lr=.013), dict(params=[shift], lr=.002)])
    clocks = tensor(time - time[0])
    weights = tensor(scores).clamp(.2, 1.) ** .5
    weights[:, :, [16, 17, 18, 19, 20, 21]] *= 1.35
    weights[:, :, [10, 11]] *= .55
    weights = weights[valid]
    active = torch.ones((len(base), prior.ROTATIONS, 1))
    active[:, 15] = 0.
    limit = tensor([.26 if k in TORSO else .53 for k in range(prior.ROTATIONS)])[None, :, None]
    trace = []
    for i in range(STEPS + 1):
        turn = step_limit(offsets, limit) * active
        local = torch.cat((base[:, :prior.ROTATIONS] @ fit.rotations(turn), source[:, 20:]), dim=1)
        local = restore_head(local, source, head)
        change_xyz = step_limit(shift, .060)
        estimate = xyz + change_xyz
        estimate = torch.cat((positions[:1], estimate[1:-1], positions[-1:]))
        joints, patch_mesh = rig.forward(local, estimate - rig.rest[0], surface=True)
        left = fit.transform(joints, left_rot, left_shift)
        delta = (fit.project(left, extrinsics, calibration) - xy).square().sum(-1)[valid]
        data = (((1 + delta / 36.).sqrt() - 1.) * weights).sum() / weights.sum()
        motion = temporal_velocity(joints, clocks)
        acceleration = temporal_velocity(motion, (clocks[1:] + clocks[:-1]) * .5)
        smooth = ((1 + (acceleration / .012).square()).sqrt() - 1.).mean()
        angular_move = temporal_velocity(local[:, :20], clocks)
        angular_smooth = temporal_velocity(angular_move, (clocks[1:] + clocks[:-1]) * .5)
        smooth_rot = (angular_smooth / .13).square().mean()
        head_position = ((joints[:, 15] - reference_joints[:, 15]) / .007).square().mean()
        head_compensation = ((local[:, 15] - source[:, 15]) / .19).square().mean()
        shape = rig.shape_loss(patch_mesh)
        prior_loss = (turn[1:-1] / .24).square().mean() + .6 * (change_xyz[1:-1] / .045).square().mean()
        loss = (data + 1.35 * smooth + .20 * smooth_rot + .95 * head_position + .2 * head_compensation
                + .17 * prior_loss + 1.25 * shape[:2].sum() + .65 * shape[2:].sum())
        if i in (0, 50, 100, STEPS):
            trace.append(dict(step=i, loss=float(loss.detach()), stereo_rmse_px=float(delta.mean().sqrt().detach()),
                              acceleration_cost=float(smooth.detach()), head_center_cost=float(head_position.detach())))
        if i < STEPS:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if i in (80, 120):
                for group in optimizer.param_groups:
                    group['lr'] *= .40
    assert np.isfinite(local.detach().numpy()).all()
    final_pose = local.detach().numpy().astype(float)
    final_xyz = estimate.detach().numpy().astype(float)
    final_pose[[0, -1]] = original[[0, -1]]
    final_xyz[[0, -1]] = origin[[0, -1]]
    return (final_pose, final_xyz), trace


def metrics(rig, original, track, geometry, clock):
    xy, valid, _, stereo, calibration, left_rot, left_shift = geometry
    rot, pelvis = (tensor(v) for v in track)
    source_rot, source_pelvis = (tensor(v) for v in original)
    with torch.no_grad():
        joints, surface = rig.forward(rot, pelvis - rig.rest[0], surface=True)
        baseline = rig.forward(source_rot, source_pelvis - rig.rest[0])
        error = (fit.project(fit.transform(joints, left_rot, left_shift), stereo, calibration) - xy).square().sum(-1)
        clock = tensor(clock - clock[0])
        speed = temporal_velocity(joints, clock)
        acceleration = temporal_velocity(speed, (clock[1:] + clock[:-1]) * .5).numpy() * (30 ** 2)
        surface_loss = rig.shape_loss(surface).tolist()
    pose = track[0]
    head = head_controls(pose)[1]
    head_ref = head_controls(original[0])[1]
    drift = np.rad2deg(np.linalg.norm(prior.vector(head_ref.swapaxes(-1, -2) @ head), axis=-1))
    center = (joints[:, 15] - baseline[:, 15]).norm(dim=-1).numpy() * 1000
    angle_velocity = np.rad2deg(np.linalg.norm(prior.vector(pose[:-1].swapaxes(-1, -2) @ pose[1:]), axis=-1))
    jitter = dict(all=np.linalg.norm(acceleration[:, [k for k in range(22) if k != 15]], axis=-1),
                  arms=np.linalg.norm(acceleration[:, ARM], axis=-1),
                  legs=np.linalg.norm(acceleration[:, LEG], axis=-1),
                  torso=np.linalg.norm(acceleration[:, TORSO], axis=-1))
    per_frame_rmse = torch.sqrt((error * valid).sum((1, 2)) / valid.sum((1, 2))).tolist()
    spans = np.linalg.norm(np.ptp(joints.numpy()[:, [7, 8, 20, 21]], axis=0), axis=-1)
    return dict(stereo_rmse_px=float(error[valid].mean().sqrt()),
                stereo_rmse_arms_px=float(error[:, :, ARM][valid[:, :, ARM]].mean().sqrt()),
                stereo_rmse_legs_px=float(error[:, :, LEG][valid[:, :, LEG]].mean().sqrt()),
                per_frame_stereo_rmse_px=per_frame_rmse,
                angular_step_p95_deg={k: float(np.percentile(angle_velocity[:, ids], 95))
                                      for k, ids in dict(arms=ARM, legs=LEG, torso=TORSO).items()},
                joint_acceleration_p95_m_s2={k: float(np.percentile(a, 95)) for k, a in jitter.items()},
                per_frame_joint_acceleration_rms_m_s2=np.sqrt((jitter['all'] ** 2).mean(axis=1)).tolist(),
                head_orientation_max_delta_deg=float(drift.max()),
                head_center_max_delta_mm=float(center.max()), head_center_p95_delta_mm=float(np.percentile(center, 95)),
                head_center_delta_per_frame_mm=center.tolist(),
                pelvis_vertical_span_mm=float(np.ptp(track[1][:, 2]) * 1000),
                ankle_wrist_bbox_diagonals_mm=(spans * 1000).tolist(),
                shoulder_elbow_surface_cost=surface_loss)


def full_mesh(model, track, beta, rest):
    rotation, pelvis = track
    with torch.no_grad():
        n = len(rotation)
        z = torch.zeros(n, 3)
        h = torch.zeros(n, 45)
        output = model(global_orient=tensor(prior.vector(rotation[:, 0])),
                       body_pose=tensor(prior.vector(rotation[:, 1:]).reshape(n, 63)),
                       transl=tensor(pelvis - rest), betas=tensor(np.repeat(beta[None], n, axis=0)),
                       left_hand_pose=h, right_hand_pose=h, jaw_pose=z, leye_pose=z, reye_pose=z,
                       expression=torch.zeros(n, 10))
    return output.vertices.numpy(), output.joints[:, :22].numpy()


def render(out, proof, rows, meshes, faces, snapshots):
    original = read(OUTS / 'robomocap_v7_official22_20261210/verification.json')
    basis, origin = np.asarray(original['basis']), np.asarray(original['origin'])
    stage = {name: world @ basis - origin for name, world in meshes.items()}
    anchor = np.asarray([view.CX, view.CY])
    bounds = [view.project(track @ side, 1.) - anchor for track in stage.values() for side in (np.eye(3), view.SIDE)]
    required = max(np.maximum(b / ([view.W, view.H] - anchor - 4), -b / (anchor - 4)).max() for b in bounds)
    scale = min(proof['scale_px_per_m'], 1. / required)
    folders = {name: out / name for name in ('flow', 'comparison')}
    for path in folders.values():
        path.mkdir(exist_ok=True)
    frame_paths = {name: [] for name in folders}
    labels = {'original': 'DV7 fitted shape and pose', 'geometry': 'Interpolation + stereo',
              'flow': 'Flow Matching + stereo'}
    for i, key in enumerate(rows):
        all_rows = {}
        for name, vertices in stage.items():
            if name == 'original' and scale == proof['scale_px_per_m']:
                frame = cv2.imread(str(SOURCE / 'rendered' / f'{key}.jpg'))
                assert frame is not None
            else:
                tiles = []
                for side, direction in (('Front', np.eye(3)), ('Side', view.SIDE)):
                    bar = np.full((34, view.W, 3), 42, np.uint8)
                    cv2.putText(bar, f'{labels[name]} | {side}', (14, 23), cv2.FONT_HERSHEY_SIMPLEX,
                                .53, (246,) * 3, 1, cv2.LINE_AA)
                    tiles.append(np.vstack((bar, view.panel(vertices[i] @ direction, faces, scale))))
                frame = np.hstack(tiles)
            all_rows[name] = frame
        for name in folders:
            path = folders[name] / f'{key}.jpg'
            image = all_rows['flow'] if name == 'flow' else np.vstack(list(all_rows.values()))
            assert cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 94])
            frame_paths[name].append(path)
        if i in snapshots:
            print(f'Comparison frame: {key}', flush=True)
    ff = Path(read(OUTS / 'initialization_ablation_20261109/model_paths.json')['body_python']).parent
    encoder = load('regen_encoder', RUN.parent / '2026-12-02_video003_v8h_temporal/encode.py')
    encoder.OUT = out
    encoded = encoder.probe(ff, ROOT / proof['video']['path'])
    ticks = np.array([r['pts'] for r in encoded['frames']])
    np.testing.assert_array_equal(ticks, original['timing_ticks'])
    assert encoded['streams'][0] == proof['video']['stream']
    names = {'flow': '全身Flow重生成', 'comparison': '全身Flow重生成对照'}
    return scale, {k: encoder.encode(ff, names[k], images, ticks, proof['video']['stream']['duration_ts'])
                   for k, images in frame_paths.items()}


def main(out, no_video):
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    proof = read(SOURCE / 'verification.json')
    assert sha(ROOT / proof['video']['path']) == proof['video']['sha256']
    assert sha(SOURCE / 'shape.json') == proof['input']['shape']['shape_file_sha256']
    assert sha(MODEL) == proof['input']['shape']['model_sha256']
    beta = np.asarray(read(SOURCE / 'shape.json')['beta'], dtype=np.float32)
    rows = read(ARCHIVE / 'window.json')['pairs']
    keys = [r['pair'] for r in rows]
    ids = [r['left_frame'] for r in rows]
    seconds = np.array([r['t_s'] for r in rows])
    time = seconds - seconds[0]
    model = smplx.SMPLX(str(MODEL), gender='neutral', num_betas=len(beta),
                       flat_hand_mean=False, use_pca=False).eval()
    rig = fit.Body(model)
    # Body uses a sum of sparse pose blend shapes. Apply the same beta template
    # displacement to its skeleton and selected skinning vertices.
    displacement = model.shapedirs @ tensor(beta)
    rig.rest = model.J_regressor @ (model.v_template + displacement)
    rig.offset = rig.rest[1:] - rig.rest[rig.parents[1:]]
    rig.local_template = rig.local_template + displacement[rig.vertices]
    rig.reference = rig.surface(rig.local_template[None])
    rest, parents = rig.rest.numpy(), np.asarray(rig.parents[:22])
    assert [int(parents[i]) for i in HEAD_CHAIN[1:]] == list(HEAD_CHAIN[:-1])
    # The original DV7 delta rotates around the shaped pelvis.
    rotation, pelvis, rw, tw, left_rot, left_shift = world_inputs(rows, proof, rest)
    pixels, valid, confidence, stereo, calibration = observations(rows, proof)
    observed, visible, ratio = targets(pixels, valid, stereo, calibration, rw, tw, rest[:22], parents)
    cam_rot = rw[:, None] @ stereo[..., :3, :3].swapaxes(-1, -2)
    cam_pos = tw[:, None] - (cam_rot @ stereo[..., :3, 3, None])[..., 0]
    intr = [[c['official_opencv_fisheye_K'][0][0], c['official_opencv_fisheye_K'][1][1],
             c['official_opencv_fisheye_K'][0][2], c['official_opencv_fisheye_K'][1][2]] for c in calibration]
    dist = [np.array(c['official_opencv_fisheye_D']).ravel() for c in calibration]
    checkpoint = WEIGHTS / 'stereo_reprojection.pt'
    digest = sha(checkpoint)
    assert digest == read(WEIGHTS / 'training.json')['trained']['stereo_reprojection']['weight_sha256']
    velocity = StereoVelocity()
    velocity.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu')['state_dict'])
    initial, learned, proposals, folds = seeds(velocity, rotation, pelvis, time,
        (observed, visible, pixels, valid, cam_rot, cam_pos, intr, dist))
    common = tensor(pixels), torch.from_numpy(valid), confidence, tensor(stereo), calibration, tensor(left_rot), tensor(left_shift)
    original = rotation, pelvis
    tracks, traces = {'original': original}, {}
    raw = metrics(rig, original, original, common, time)
    ranked = np.argsort(-np.asarray(raw['per_frame_joint_acceleration_rms_m_s2']))
    snapshots = []
    for i in ranked:
        i = int(i) + 1
        if all(abs(i - j) >= 10 for j in snapshots):
            snapshots.append(i)
        if len(snapshots) >= 3:
            break
    print('Original pose', {k: raw[k] for k in ('stereo_rmse_px', 'joint_acceleration_p95_m_s2')},
          'largest jumps', [ids[i] for i in snapshots], flush=True)
    for name, seed in [('geometry', initial), ('flow', learned)]:
        print('Refining', name, flush=True)
        tracks[name], traces[name] = solve(rig, rotation, pelvis, *seed, common, time)
    scores = {name: metrics(rig, original, track, common, time) for name, track in tracks.items()}
    # Evaluate Flow's proposed pose before the solver with the same wrist, head
    # and endpoint policy. The same check is applied to the interpolation seed.
    for name, (head_seed, position_seed) in [('interpolation_seed', initial), ('flow_seed', learned)]:
        locked = restore_head(tensor(head_seed), tensor(rotation), head_controls(tensor(rotation))[1]).numpy()
        scores[name] = metrics(rig, original, (locked, position_seed), common, time)
    print({label: {k: value[k] for k in ('stereo_rmse_px', 'joint_acceleration_p95_m_s2',
           'head_center_max_delta_mm')} for label, value in scores.items()}, flush=True)
    archive = out / 'regenerated_poses.npz'
    np.savez_compressed(archive, betas=beta, frames=ids, world_time=time,
                        **{f'{k}_{part}': data for k, track in tracks.items()
                           for part, data in zip(('rotations', 'pelvis'), track)})
    assert all(np.array_equal(r[[0, -1]], rotation[[0, -1]]) for r, _ in tracks.values())
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT))
    diff = prior.vector(tracks['geometry'][0].swapaxes(-1,-2) @ tracks['flow'][0])
    flow_delta = np.rad2deg(np.linalg.norm(diff, axis=-1))
    proof_out = dict(source_video=proof['video'], source_verification_sha256=sha(SOURCE / 'verification.json'),
                     input_pose_shards=proof['body_fit_shards'], shape_sha256=sha(SOURCE / 'shape.json'),
                     model_sha256=sha(MODEL), flow_sha256=digest, detection_sha256=proof['input']['detection_sha256'],
                     camera_pose_sha256=proof['camera_pose_sha256'], frame_ids=ids,
                     masked_frame_folds=[[ids[i] for i in section] for section in folds],
                     confirmed_seed_has_no_hidden_original_values=True, anchors=[ids[0], ids[-1]],
                     joint_acceleration_peak_frame_ids=[ids[i] for i in snapshots],
                     flow_proposal_rot_deg_rms=float(np.rad2deg(np.sqrt((proposals[1:-1, :-1] ** 2).sum(-1).mean()))),
                     flow_vs_geometry_mean_rotation_deg=float(flow_delta[1:-1, :20].mean()),
                     retained_image_points=int(valid.sum()), reliable_triangulated_points=int(visible.sum()),
                     neutral_scale_alignment=ratio, scores=scores, traces=traces,
                     output_pose_sha256=sha(archive), execution_head=head,
                     worktree_dirty=dirty, exit_status=0)
    write(out / 'verification.json', proof_out)
    if not no_video:
        meshes = {}
        for name, track in tracks.items():
            vertices, joints = full_mesh(model, track, beta, rest[0])
            expected = rig.forward(tensor(track[0]), tensor(track[1]) - rig.rest[0]).numpy()
            np.testing.assert_allclose(joints, expected, rtol=0, atol=3e-6)
            meshes[name] = vertices
        scale, videos = render(out, proof, keys, meshes, model.faces, snapshots)
        proof_out.update(scale_px_per_m=scale, videos=videos)
        write(out / 'verification.json', proof_out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--no-video', action='store_true')
    args = parser.parse_args()
    main(args.out.resolve(), args.no_video)
