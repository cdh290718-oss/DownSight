"""Test frozen stereo-trained weights on the excluded v7 clip."""
import argparse
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import smplx
import torch

from egosmplx_pipeline.io import read, sha, write
from data import features, PREVIOUS, prior, ROOT
from fit import StereoVelocity
from guided import optimize
from train import load_rest, WEIGHTS


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def infer(model, world, pelvis, observed, triangulated, repair,
          pixel, valid, camera_rotation, camera_center, intr, distortion, is_stereo):
    n = len(world)
    ends = n - prior.WINDOW
    starts = list(range(0, ends + 1, prior.WINDOW // 2))
    if starts[-1] != ends:
        starts.append(ends)
    contexts, masks, frames = [], [], []
    for start in starts:
        section = slice(start, start + prior.WINDOW)
        local, position = world[section].copy(), pelvis[section]
        heading = prior.local_coordinate(local[:, 0])
        local[:, 0] = heading.T @ local[:, 0]
        origin = position[0]
        shifted = (position - origin) @ heading
        context = prior.encode(local, shifted, (observed[section] - origin) @ heading,
                               triangulated[section], repair[section])
        if is_stereo:
            record = features(pixel[section], valid[section], heading.T @ camera_rotation[section],
                              (camera_center[section] - origin) @ heading, intr, distortion, shifted)
            context = np.concatenate((context, record), axis=-1)
        contexts.append(context)
        masks.append(repair[section])
        frames.append(heading)
    sampled = prior.sample(model, torch.from_numpy(np.stack(contexts)), torch.from_numpy(np.stack(masks)),
                           torch.device('cpu'))
    weights = np.maximum(.15, np.hanning(prior.WINDOW))
    full, norm = np.zeros((n, prior.CHANNELS, 3)), np.zeros(n)
    for start, delta, heading in zip(starts, sampled, frames):
        section = slice(start, start + prior.WINDOW)
        delta[:, -1] = delta[:, -1] @ heading.T
        full[section] += weights[:, None, None] * delta
        norm[section] += weights
    direction = full / norm[:, None, None]
    caps = np.r_[np.repeat(np.deg2rad(32), prior.ROTATIONS), .05 / prior.METRES_PER_UNIT]
    return direction * np.minimum(1., caps[None] / np.maximum(np.linalg.norm(direction, axis=-1), 1e-9))[..., None]


def main(out, render):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    past = load('previous_body_clip', ROOT / 'runs/2026-12-11_robomocap_fullbody_flow/clip.py')
    fit = load('previous_body_geometry', ROOT / 'runs/2026-12-11_robomocap_v7_fullbody_refine/refine.py')
    renderer = fit.load('v7_renderer', 'runs/2026-12-10_robomocap_v7_official22_video/render.py')
    source = renderer.SOURCE
    proof = read(fit.PREV / 'verification.json')
    window = read(source / 'window.json')
    frames = [r['left_frame'] for r in window['pairs']]
    keys = [r['pair'] for r in window['pairs']]
    assert frames == proof['frame_ids']
    body, root, delta, translation, beta, *_ = renderer.body_track(keys, read(source / 'projection_summary.json'))
    left_path = source / window['session'] / 'cameras/poses.npz'
    assert sha(left_path) == proof['camera_sha256']
    with np.load(left_path, allow_pickle=False) as arr:
        left_to_world = arr['T_world_left_eye'][frames].astype(float)
    rw, tw = left_to_world[:, :3, :3], left_to_world[:, :3, 3]
    rest, parents = load_rest()
    v7 = np.concatenate(((prior.matrix(delta) @ prior.matrix(root))[:, None], prior.matrix(body)), axis=1)
    canonical = v7[:, :prior.ROTATIONS].copy()
    canonical[:, 0] = rw @ canonical[:, 0]
    pelvis_world = (rw @ (rest[0] + translation)[..., None])[..., 0] + tw
    layer = smplx.SMPLX(str(WEIGHTS), gender='neutral', num_betas=10,
                        use_pca=False, flat_hand_mean=False).eval()
    rig = fit.Body(layer)
    xy, camera, valid, calibration = fit.observations(source, keys)
    stereo = camera.numpy()
    camera_rot = rw[:, None] @ stereo[..., :3, :3].transpose(0, 1, 3, 2)
    camera_pos = tw[:, None] - (camera_rot @ stereo[..., :3, 3, None])[..., 0]
    intr = [[c['official_opencv_fisheye_K'][0][0], c['official_opencv_fisheye_K'][1][1],
             c['official_opencv_fisheye_K'][0][2], c['official_opencv_fisheye_K'][1][2]] for c in calibration]
    dist = [np.array(c['official_opencv_fisheye_D']).reshape(-1) for c in calibration]
    training = read(out / 'training.json')
    models, checkpoints = {}, {}
    for name in ('previous', 'stereo_condition', 'stereo_reprojection'):
        path = PREVIOUS / 'fullbody_flow.pt' if name == 'previous' else out / f'{name}.pt'
        current = prior.Velocity() if name == 'previous' else StereoVelocity()
        checkpoints[name] = sha(path)
        expected = (training['initialized_from_sha256'] if name == 'previous' else
                    training['trained'][name]['weight_sha256'])
        assert checkpoints[name] == expected
        current.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['state_dict'])
        models[name] = current
    base_j = rig.forward(fit.tensor(v7), fit.tensor(translation))
    base_pixels = fit.project(base_j, camera, calibration)
    automatic_path = ROOT / 'outputs/robomocap_10h_3s_20261208/detections.json'
    automatic = read(automatic_path)
    map_ids = {5: 16, 6: 17, 7: 18, 8: 19, 62: 21, 41: 20, 9: 1, 10: 2, 11: 4, 12: 5, 13: 7, 14: 8}
    assert set(automatic['native_ids']) == set(map_ids)
    ids = [map_ids[i] for i in automatic['native_ids']]
    detected = np.zeros_like(xy.numpy())
    tracked = np.zeros_like(valid.numpy())
    size = np.array([c['official_opencv_fisheye_size'] for c in calibration])
    for i, key in enumerate(keys):
        values = np.array([s['xy'] for s in automatic['observations'][key]])
        detected[i][:, ids] = values
        tracked[i][:, ids] = ((values >= 0) & (values < size[:, None])).all(axis=-1)
    tracks, scores = {}, {}
    for label, points, visible in (('official22_projection', xy.numpy(), valid.numpy()),
                                   ('actual12_detector', detected, tracked)):
        targets, visible_points = fit.tensor(points), torch.from_numpy(visible)
        tri, dual = past.triangulate(points, visible, stereo, calibration)
        tri_world = tri @ rw.transpose(0, 2, 1) + tw[:, None]
        lengths = np.linalg.norm(tri[:, 1:] - tri[:, parents[1:]], axis=-1)
        keep = dual[:, 1:] & dual[:, parents[1:]] & (lengths > .06)
        ratio = float(np.clip(np.median((np.linalg.norm(rest[1:] - rest[parents[1:]], axis=-1)
                                         / np.maximum(lengths, .01))[keep]), .80, 1.25))
        pelvis_proxy = np.where(dual[:, :1], tri_world[:, 0], pelvis_world)
        observed = (tri_world - pelvis_proxy[:, None]) * ratio + pelvis_proxy[:, None]
        repair = past.mask_repairs(v7[:, :prior.ROTATIONS], base_pixels.numpy(), points, visible)
        tracks[label], scores[label] = {}, {}

        def record(name, pose, transl):
            j, surface = rig.forward(fit.tensor(pose), fit.tensor(transl), surface=True)
            uv = fit.project(j, camera, calibration)
            error = (uv - targets).square().sum(-1)
            arm = visible_points[:, :, 16:20]
            scores[label][name] = dict(rmse_px=float(error[visible_points].mean().sqrt()),
                shoulder_elbow_rmse_px=float(error[:, :, 16:20][arm].mean().sqrt()),
                shoulder_surface_cost=rig.shape_loss(surface).tolist()[:2])
            tracks[label][name] = (pose, transl)
        record('v7', v7, translation)
        for name, model in models.items():
            residual = infer(model, canonical, pelvis_world, observed, dual, repair, points, visible,
                             camera_rot, camera_pos, intr, dist, name != 'previous')
            for method, alpha in (('direct', .25), ('guided', None)):
                if alpha is None:
                    p, t, _ = optimize(fit, rig, fit.tensor(v7), fit.tensor(translation),
                                       fit.tensor(left_to_world), targets, camera, visible_points,
                                       calibration, residual, repair, .80)
                else:
                    p = v7.copy()
                    p[:, :prior.ROTATIONS] = p[:, :prior.ROTATIONS] @ prior.matrix(residual[:, :prior.ROTATIONS] * alpha)
                    t = translation + (rw.transpose(0, 2, 1) @ residual[:, -1, :, None])[..., 0] * prior.METRES_PER_UNIT * alpha
                record(f'{name}_{method}', p, t)
        print(label, scores[label], flush=True)
    pose, trans = tracks['official22_projection']['stereo_reprojection_guided']
    np.testing.assert_allclose(pose[:, 20:], v7[:, 20:], atol=1e-7, rtol=0)
    angles = prior.vector(pose).astype(np.float32)
    out_pose = out / 'stereo_flow_pose.npz'
    np.savez_compressed(out_pose, body_pose=angles[:, 1:], global_orient=angles[:, 0],
                        transl=trans, betas=beta, frames=frames)
    # Official rotations remain unseen until pose selection, geometry scores and outputs are fixed.
    with np.load(past.REFERENCE, allow_pickle=False) as motion:
        selected = [r['reference_index'] for r in read(source / 'comparison.json')['rows']]
        official = np.concatenate((prior.matrix(motion['global_orient'][selected])[:, None],
                                   prior.matrix(motion['body_pose'][selected, :19])), axis=1)
    for label, methods in tracks.items():
        for name, (p, _) in methods.items():
            local = p[:, :prior.ROTATIONS].copy()
            local[:, 0] = rw @ local[:, 0]
            dif = np.rad2deg(np.linalg.norm(prior.vector(local.swapaxes(-1, -2) @ official), axis=-1))
            scores[label][name].update(official_body_mean_deg=float(dif.mean()),
                official_shoulder_elbow_mean_deg=float(dif[:, [13, 14, 16, 17, 18, 19]].mean()))
    result = dict(exit_status=0, scores=scores, held_out_frames=frames, camera_sha256=sha(left_path),
                  model_sha256=checkpoints, prior_pose_sha256=sha(out_pose),
                  real_detector_sha256=sha(automatic_path), original_v7=proof['video'])
    if render:
        vertices = renderer.mesh(layer, angles[:, 1:], angles[:, 0], np.zeros_like(delta), trans, beta)
        fit.OUT = out
        result['videos'] = fit.render(vertices @ rw.transpose(0, 2, 1) + tw[:, None],
                                      rig.faces, frames, fit.PREV, proof, 'robomocap_stereo_trained_flow')
    write(out / 'clip.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    main(args.out.resolve(), args.render)
