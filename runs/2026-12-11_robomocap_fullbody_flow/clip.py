"""Apply the frozen full-body flow to a participant held out from training."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
import smplx
import torch

from egosmplx_pipeline.io import read, sha, write
import model as flow
from guided import optimize
from train import load_rest, WEIGHTS


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
REFERENCE = ROOT / 'outputs/robomocap_wrist_convention_check_20261209/input/smplx.npz'


def triangulate(xy, valid, stereo, calibration):
    rays = []
    for side, camera in enumerate(calibration):
        rays.append(cv2.fisheye.undistortPoints(
            xy[:, side].reshape(-1, 1, 2).astype(float),
            np.asarray(camera['official_opencv_fisheye_K']),
            np.asarray(camera['official_opencv_fisheye_D']).reshape(-1)
        ).reshape(len(xy), -1, 2))
    points = []
    for a, b, cam in zip(*rays, stereo):
        xyz = cv2.triangulatePoints(cam[0, :3], cam[1, :3], a.T, b.T).T
        points.append(xyz[:, :3] / xyz[:, 3:4])
    points = np.stack(points)
    keep = valid.all(1) & np.isfinite(points).all(-1) & (points[..., 2] > 0)
    points[~keep] = 0.
    return points, keep


def mask_repairs(initial, pixels, obs, valid):
    delta = np.linalg.norm(pixels - obs, axis=-1)
    err = (delta * valid).sum(1) / np.maximum(valid.sum(1), 1)
    uncertain = np.zeros((len(initial), flow.CHANNELS), dtype=bool)
    parent_observed = {
        0: [0, 1, 2], 1: [4], 2: [5], 3: [6], 4: [7], 5: [8], 6: [9],
        7: [10], 8: [11], 9: [12, 13, 14], 10: [10], 11: [11], 12: [15],
        13: [16], 14: [17], 15: [], 16: [16, 18], 17: [17, 19],
        18: [18, 20], 19: [19, 21], 20: [0, 1, 2],
    }
    # Rotation jumps use the local matrices and are invariant to camera heading.
    change = np.rad2deg(np.linalg.norm(flow.vector(initial[:-1].swapaxes(-1, -2) @ initial[1:]), axis=-1))
    spikes = np.vstack((change[:1], change))
    for joint, ids in parent_observed.items():
        if ids:
            limit = 9. if joint in (13, 14, 16, 17, 18, 19) else 14.
            uncertain[:, joint] = (err[:, ids].max(1) > limit) | (~valid[:, :, ids].any((1, 2)))
        if joint < flow.ROTATIONS:
            uncertain[:, joint] |= spikes[:, joint] > 10.
    # Avoid toggling the arm correction at isolated single frames.
    uncertain[:, 13:20] |= gaussian_filter1d(uncertain[:, 13:20].astype(float), 1., axis=0) > .18
    return uncertain


def infer(model, world, pelvis, observed, visible, repair):
    n = len(world)
    starts = list(range(0, n - flow.WINDOW + 1, flow.WINDOW // 2))
    if starts[-1] != n - flow.WINDOW:
        starts.append(n - flow.WINDOW)
    contexts, masked, headings = [], [], []
    for start in starts:
        section = slice(start, start + flow.WINDOW)
        state, positions = world[section].copy(), pelvis[section]
        yaw = flow.local_coordinate(state[:, 0])
        state[:, 0] = yaw.T @ state[:, 0]
        origin = positions[0]
        contexts.append(flow.encode(state, (positions - origin) @ yaw, (observed[section] - origin) @ yaw,
                                    visible[section], repair[section]))
        masked.append(repair[section])
        headings.append(yaw)
    sample = flow.sample(model, torch.from_numpy(np.stack(contexts)),
                         torch.from_numpy(np.stack(masked)), torch.device('cpu'))
    full, norm = np.zeros((n, flow.CHANNELS, 3)), np.zeros(n)
    weights = np.maximum(.15, np.hanning(flow.WINDOW))
    for start, delta, yaw in zip(starts, sample, headings):
        window = slice(start, start + flow.WINDOW)
        delta[:, -1] = delta[:, -1] @ yaw.T
        full[window] += weights[:, None, None] * delta
        norm[window] += weights
    result = full / norm[:, None, None]
    magnitude = np.linalg.norm(result, axis=-1)
    caps = np.r_[np.repeat(np.deg2rad(32), flow.ROTATIONS), .05 / flow.METRES_PER_UNIT]
    return result * np.minimum(1., caps[None] / np.maximum(magnitude, 1e-9))[..., None]


def main(out):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location('wholebody_geometry',
        ROOT / 'runs/2026-12-11_robomocap_v7_fullbody_refine/refine.py')
    fit = module_from_spec(spec)
    spec.loader.exec_module(fit)
    renderer = fit.load('v7_renderer', 'runs/2026-12-10_robomocap_v7_official22_video/render.py')
    source = renderer.SOURCE
    proof = read(fit.PREV / 'verification.json')
    window = read(source / 'window.json')
    frames = [p['left_frame'] for p in window['pairs']]
    keys = [p['pair'] for p in window['pairs']]
    assert frames == proof['frame_ids'] and sha(ROOT / proof['video']['path']) == proof['video']['sha256']
    body, root, delta, transl, betas, *_ = renderer.body_track(keys, read(source / 'projection_summary.json'))
    cameras = source / window['session'] / 'cameras/poses.npz'
    assert sha(cameras) == proof['camera_sha256']
    with np.load(cameras, allow_pickle=False) as data:
        world_from_left = data['T_world_left_eye'][frames].astype(float)
    rw, tw = world_from_left[:, :3, :3], world_from_left[:, :3, 3]
    root_rot = flow.matrix(delta) @ flow.matrix(root)
    v7 = np.concatenate((root_rot[:, None], flow.matrix(body)), axis=1)
    global_pose = v7[:, :flow.ROTATIONS].copy()
    global_pose[:, 0] = rw @ global_pose[:, 0]
    rest, parents = load_rest()
    absolute_pelvis = (rw @ (rest[0] + transl)[..., None])[..., 0] + tw
    layer = smplx.SMPLX(str(WEIGHTS), gender='neutral', num_betas=10,
                        use_pca=False, flat_hand_mean=False).eval()
    rig = fit.Body(layer)
    xy, stereo, valid, calibration = fit.observations(source, keys)
    positions = rig.forward(fit.tensor(v7), fit.tensor(transl))
    pixels = fit.project(positions, stereo, calibration)
    tri, visible = triangulate(xy.numpy(), valid.numpy(), stereo.numpy(), calibration)
    tri_world = tri @ rw.transpose(0, 2, 1) + tw[:, None]
    lengths = np.linalg.norm(tri[:, 1:] - tri[:, parents[1:]], axis=-1)
    keep = visible[:, 1:] & visible[:, parents[1:]] & (lengths > .06)
    neutral_lengths = np.linalg.norm(rest[1:] - rest[parents[1:]], axis=1)
    ratio = float(np.clip(np.median((neutral_lengths / np.maximum(lengths, .01))[keep]), .80, 1.25))
    estimated_pelvis = np.where(visible[:, :1], tri_world[:, 0], absolute_pelvis)
    # The model was trained on shape-consistent center observations. Align the
    # triangulated skeleton's scale to neutral and keep its pelvis observation.
    observed = (tri_world - estimated_pelvis[:, None]) * ratio + estimated_pelvis[:, None]
    mask = mask_repairs(v7[:, :flow.ROTATIONS], pixels.numpy(), xy.numpy(), valid.numpy())
    assert mask.any()
    training = read(out / 'training.json')
    weight = out / 'fullbody_flow.pt'
    assert sha(weight) == training['checkpoint_sha256']
    model = flow.Velocity()
    model.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True)['state_dict'])
    correction = infer(model, global_pose, absolute_pelvis, observed, visible, mask)
    inspected, tracks, solver_trace = {}, {}, {}

    def assess(label, rotation, new_trans):
        j, surface = rig.forward(fit.tensor(rotation), fit.tensor(new_trans), surface=True)
        uv = fit.project(j, stereo, calibration)
        err = (uv - xy).square().sum(-1)
        shape = rig.shape_loss(surface).tolist()[:2]
        rmse = float(err[valid].mean().sqrt())
        arm_error = float(err[:, :, 16:20][valid[:, :, 16:20]].mean().sqrt())
        inspected[label] = dict(rmse_px=rmse, shoulder_elbow_rmse_px=arm_error, shoulder_surface_cost=shape)
        tracks[label] = (rotation, new_trans, j.numpy())

    assess('v7', v7, transl)
    for blend in (.25, .50, .75, 1.):
        rotation = v7.copy()
        rotation[:, :flow.ROTATIONS] = v7[:, :flow.ROTATIONS] @ flow.matrix(correction[:, :flow.ROTATIONS] * blend)
        offset = (rw.transpose(0, 2, 1) @ correction[:, -1, :, None])[..., 0] * flow.METRES_PER_UNIT * blend
        assess(f'direct_{blend:.2f}', rotation, transl + offset)
    for label, strength in (('geometry', 0.), ('geometry_and_flow', .80)):
        fitted, shift, trace = optimize(fit, rig, fit.tensor(v7), fit.tensor(transl),
                                        fit.tensor(world_from_left), xy, stereo, valid, calibration,
                                        correction, mask, strength)
        assess(label, fitted, shift)
        solver_trace[label] = trace
        print(label, inspected[label], flush=True)
    zero, guided = (inspected[tag] for tag in ('geometry', 'geometry_and_flow'))
    accepted = (guided['rmse_px'] <= zero['rmse_px'] + .30
                and guided['shoulder_elbow_rmse_px'] <= zero['shoulder_elbow_rmse_px'] + .35
                and sum(guided['shoulder_surface_cost']) <= sum(zero['shoulder_surface_cost']) + .005)
    rendered = 'geometry_and_flow'
    p, trans, _ = tracks[rendered]
    angles = flow.vector(p).astype(np.float32)
    file = out / 'fullbody_flow_clip_pose.npz'
    np.savez_compressed(file, body_pose=angles[:, 1:], global_orient=angles[:, 0],
                        transl=trans, betas=betas, frames=frames)
    np.testing.assert_allclose(p[:, 20:], v7[:, 20:], atol=1e-7)
    print(f'Guided flow poses saved before official evaluation. Geometry gate passed: {accepted}.', flush=True)
    # Open the official reference only after the guard and diagnostic variant are fixed.
    score_rows = read(source / 'comparison.json')['rows']
    with np.load(REFERENCE, allow_pickle=False) as official:
        ids = [item['reference_index'] for item in score_rows]
        body_ref = flow.matrix(official['body_pose'][ids, :19])
        root_ref = flow.matrix(official['global_orient'][ids])
        official_pelvis = official['pelvis'][ids]
    official_metrics = {}
    for label, (pose, position, joints) in tracks.items():
        world_rot = np.concatenate(((rw @ pose[:, 0])[:, None], pose[:, 1:flow.ROTATIONS]), axis=1)
        target = np.concatenate((root_ref[:, None], body_ref), axis=1)
        distances = np.rad2deg(np.linalg.norm(flow.vector(world_rot.swapaxes(-1, -2) @ target), axis=-1))
        pelvis = (rw @ (rest[0] + position)[..., None])[..., 0] + tw
        official_metrics[label] = dict(local_rotation_mean_deg=float(distances.mean()),
            shoulder_elbow_mean_deg=float(distances[:, [13, 14, 16, 17, 18, 19]].mean()),
            pelvis_mean_mm=float(np.linalg.norm(pelvis - official_pelvis, axis=-1).mean() * 1000))
    mesh = renderer.mesh(layer, angles[:, 1:], angles[:, 0], np.zeros_like(delta), trans, betas)
    world_mesh = mesh @ rw.transpose(0, 2, 1) + tw[:, None]
    fit.OUT = out
    videos = fit.render(world_mesh, rig.faces, frames, fit.PREV, proof, 'robomocap_body_flow')
    result = dict(exit_status=0, frames=frames, source_video=proof['video'], videos=videos,
                  checkpoint_sha256=sha(weight), output_pose_sha256=sha(file), camera_sha256=sha(cameras),
                  official_reference_sha256=sha(REFERENCE), rendered=rendered, geometry_gate_passed=accepted,
                  shape_ratio=ratio, active_repairs_per_channel=mask.sum(0).tolist(),
                  geometry=inspected, solver_trace=solver_trace, official=official_metrics)
    write(out / 'clip.json', result)
    print(f'Compared geometry strengths: {inspected}', flush=True)
    print(f'Held-out clip official reference comparison: {official_metrics}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    main(parser.parse_args().out.resolve())
