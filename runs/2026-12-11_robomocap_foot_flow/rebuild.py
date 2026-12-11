"""Regenerate only the masked SMPL-X ankles from synchronized shoe-marker targets."""
import argparse
import importlib.util
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import smplx
from smplx.lbs import batch_rodrigues
import torch
import torch.nn.functional as F

from egosmplx_pipeline import golden_d_views as display
from egosmplx_pipeline.io import read, sha, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUTS = ROOT / 'outputs'
STEREO = OUTS / 'robomocap_stereo_fullbody_flow_20261211'
ARCHIVE = OUTS / 'robomocap_foot_alignment_20261211'
ANKLES = (7, 8)
FOREFOOT = (10, 11)
SESSIONS = ('DR03_session003', 'D03_session013')
sys.path.insert(0, str(RUN.parent / '2026-12-11_robomocap_stereo_fullbody_flow'))
from clip import infer
from data import image_points, load_cameras, prior
from fit import StereoVelocity


def tensor(data):
    return torch.as_tensor(data, dtype=torch.float32)


def unit(data):
    return data / np.maximum(np.linalg.norm(data, axis=-1, keepdims=True), 1e-9)


def directions(points):
    ahead = points[..., 1:3, :].mean(axis=-2) - points[..., 0, :]
    across = points[..., 2, :] - points[..., 1, :]
    return np.stack((unit(ahead), unit(across)), axis=-2)


def axes(points):
    ahead, across = np.moveaxis(directions(points), -2, 0)
    across = unit(across - (ahead * across).sum(axis=-1, keepdims=True) * ahead)
    return np.stack((ahead, across, np.cross(ahead, across)), axis=-1)


def interpolate_axes(markers, valid, time):
    result = []
    for side in range(2):
        seen = valid[:, side]
        assert seen.sum() >= 2
        clock = time[seen]
        path = Slerp(clock, Rotation.from_matrix(axes(markers[seen, side])))
        result.append(path(time.clip(clock[0], clock[-1])).as_matrix())
    return np.stack(result, axis=1)


class Feet:
    """Run the regular SMPL-X skinning equations on the six measured patches."""
    def __init__(self, layer, param, beta):
        self.layer, self.param = layer, param
        self.beta = np.broadcast_to(beta, (len(param['transl']), len(beta))).copy()
        self.rest_vertices = layer.v_template + layer.shapedirs @ tensor(beta)
        self.rest = layer.J_regressor @ self.rest_vertices
        self.parents = layer.parents.tolist()
        self.rotations = np.concatenate([
            param[key].reshape(len(self.beta), -1, 3) if key in param else
            np.zeros((len(self.beta), 1, 3), np.float32)
            for key in ('global_orient', 'body_pose', 'jaw_pose', 'leye_pose', 'reye_pose',
                        'left_hand_pose', 'right_hand_pose')
        ], axis=1)
        rotations = prior.matrix(self.rotations)
        # Seed and optimizer must never access the values of the two masked joints.
        rotations[:, ANKLES] = np.eye(3)
        self.frozen = tensor(rotations)
        self.groups = layer.lbs_weights.numpy().argmax(axis=1)
        patches = display.SOLE_PATCHES
        centers = self.rest_vertices.numpy()[patches].mean(axis=2)
        joints = self.rest.numpy()
        match = np.argmin(np.linalg.norm(centers[:, 0, None] - joints[None, ANKLES], axis=-1), axis=1)
        assert sorted(match.tolist()) == [0, 1]
        resolved = []
        for side, index in enumerate(np.argsort(match)):
            x = centers[index, 1:, 0]
            medial = int(np.argmin(x) if joints[ANKLES[side],0] > joints[0,0] else np.argmax(x))
            resolved.append(patches[index, [0, 1 + medial, 2 - medial]])
        self.patches = np.array(resolved)
        selected = self.patches.ravel()
        self.weights = layer.lbs_weights[selected]
        posedirs = layer.posedirs.reshape(486, -1, 3)[:, selected].reshape(54, 9, -1)
        self.ankle_dirs = posedirs[np.array(ANKLES) - 1].reshape(18, -1)
        base_correction = (self.frozen[:, 1:] - torch.eye(3)).reshape(len(self.beta), 486)
        self.template = self.rest_vertices[selected] + (base_correction @ posedirs.reshape(486, -1)).reshape(-1, 24, 3)
        self.world, self.joints = self.fk(self.frozen)
        self.ankle_parents = self.world[:, [self.parents[j] for j in ANKLES]]

    def fk(self, rotations):
        world = [rotations[:, 0]]
        joints = [self.rest[0] + tensor(self.param['transl'])]
        for j, p in enumerate(self.parents[1:], 1):
            world.append(world[p] @ rotations[:, j])
            joints.append(joints[p] + (world[p] @ (self.rest[j] - self.rest[p])))
        return torch.stack(world, 1), torch.stack(joints, 1)

    def forward(self, ankles):
        world, joints = self.world.clone(), self.joints.clone()
        ankle_world = self.ankle_parents @ ankles
        world[:, ANKLES] = ankle_world
        world[:, FOREFOOT] = ankle_world @ self.frozen[:, FOREFOOT]
        offset = self.rest[list(FOREFOOT)] - self.rest[list(ANKLES)]
        joints[:, FOREFOOT] = self.joints[:, ANKLES] + (ankle_world @ offset[..., None])[..., 0]
        moves = joints - (world @ self.rest[None, ..., None])[..., 0]
        correction = (ankles - torch.eye(3)).flatten(1) @ self.ankle_dirs
        posed = self.template + correction.reshape(-1, 24, 3)
        blend = (self.weights @ world.flatten(2)).reshape(-1, 24, 3, 3)
        vertices = (blend @ posed[..., None])[..., 0] + self.weights @ moves
        return vertices.reshape(-1, 2, 3, 4, 3).mean(dim=3)

    @torch.no_grad()
    def mesh(self, ankles=None):
        params = dict(self.param)
        if ankles is not None:
            body = params['body_pose'].copy().reshape(-1, 21, 3)
            body[:, np.array(ANKLES) - 1] = prior.vector(ankles)
            params['body_pose'] = body.reshape(-1, 63)
        n = len(self.beta)
        params.update(betas=self.beta, jaw_pose=np.zeros((n, 3)), leye_pose=np.zeros((n, 3)),
                      reye_pose=np.zeros((n, 3)), expression=np.zeros((n, 10)))
        result = self.layer(**{key: tensor(value) for key, value in params.items()})
        return result.vertices.numpy(), result.joints[:, :22].numpy(), params['body_pose']


def seed_ankles(feet, target):
    # Apply the required sole rotation in world space and transform it into each shin.
    parent = feet.ankle_parents.numpy()
    result = feet.frozen[:, ANKLES].numpy()
    for _ in range(4):
        current = axes(feet.forward(tensor(result)).numpy())
        result = parent.swapaxes(-1, -2) @ target @ current.swapaxes(-1, -2) @ parent @ result
        result = prior.matrix(prior.vector(result))
    return result


def flow_inputs(feet, paths, clock, calibration):
    camera, center, ok, intr, dist, sizes = load_cameras(paths['cameras'].parents[1], calibration, clock)[0]
    # Foot centers of the published fit depend on masked ankle rotations.
    joints = feet.joints[:, :22].numpy().copy().astype(float)
    available = np.ones(joints.shape[:2], dtype=bool)
    available[:, FOREFOOT] = False
    joints[:, FOREFOOT] = joints[:, ANKLES]
    pixel, valid = image_points(joints, camera, center, intr, dist, sizes, ok)
    valid &= available[:, None]
    repair = np.zeros((len(joints), prior.CHANNELS), bool)
    repair[:, ANKLES] = True
    return joints, available, pixel, valid, camera, center, intr, dist, repair


def proposal(model, feet, seed, pelvis, context):
    joints, available, pixel, valid, camera, center, intr, dist, repair = context
    base = feet.frozen[:, :prior.ROTATIONS].numpy().astype(float)
    base[:, ANKLES] = seed
    residual = infer(model, base, pelvis, joints, available, repair, pixel, valid, camera, center, intr, dist, True)
    return residual[:, ANKLES]


def fit(feet, seed, markers, seen, flow=None):
    base = tensor(seed)
    target = tensor(np.where(seen[..., None, None], directions(markers), 0.))
    weights = tensor(seen)
    coarse = feet.forward(base).detach()
    correction = torch.zeros(seed.shape[:2] + (3,), requires_grad=True)
    optimizer = torch.optim.LBFGS([correction], max_iter=60, line_search_fn='strong_wolfe',
                                  tolerance_grad=2e-7, tolerance_change=1e-10)
    if flow is None:
        residual = torch.zeros_like(correction)
        prior_weight = torch.full_like(weights, .035)
    else:
        residual = .33 * tensor(flow)
        prior_weight = .035 + .11 * (1 - weights)

    def angles():
        return base @ batch_rodrigues(correction.reshape(-1, 3)).reshape_as(base)

    def closure():
        optimizer.zero_grad()
        sole = feet.forward(angles())
        ahead = F.normalize(sole[:, :, 1:].mean(dim=2) - sole[:, :, 0], dim=-1)
        across = F.normalize(sole[:, :, 2] - sole[:, :, 1], dim=-1)
        direction = torch.stack((ahead, across), dim=2)
        mismatch = (direction - target).square().sum(dim=(-2, -1))
        observed = (mismatch * weights).sum() / weights.sum()
        # Couple neighboring poses and avoid changes to the marker-based foot trajectory.
        second = (sole[2:] - 2 * sole[1:-1] + sole[:-2]) - (
                  coarse[2:] - 2 * coarse[1:-1] + coarse[:-2])
        temporal = (second / .14).square().mean()
        continuity = (correction[1:] - correction[:-1]).square().mean()
        regularizer = ((correction - residual).square().sum(dim=-1) * prior_weight).mean()
        loss = observed + .20 * temporal + .23 * continuity + regularizer
        loss.backward()
        return loss

    optimizer.step(closure)
    result = angles().detach().numpy()
    assert np.isfinite(result).all()
    return result


def heldout_indices(n):
    # Two fixed blocks check temporal filling at different phases of each motion.
    blocked = np.zeros(n, dtype=bool)
    blocked[22:28] = True
    blocked[56:62] = True
    return blocked


def assess(marks, markers, valid, low):
    vectors, observed = directions(marks), directions(markers)
    tilt = np.rad2deg(np.arcsin(np.clip(vectors[..., 2], -1, 1)))
    reference = np.rad2deg(np.arcsin(np.clip(observed[..., 2], -1, 1)))
    error = np.rad2deg(Rotation.from_matrix((axes(marks).swapaxes(-1, -2) @ axes(markers))[valid]).magnitude())
    low_heights = marks[..., 2].min(axis=-1)
    return dict(
        roll_marker_mae_deg=[float(np.mean(abs(tilt[valid[:, i], i, 1] - reference[valid[:, i], i, 1]))) for i in range(2)],
        pitch_marker_mae_deg=[float(np.mean(abs(tilt[valid[:, i], i, 0] - reference[valid[:, i], i, 0]))) for i in range(2)],
        frame_orientation_mae_deg=float(error.mean()),
        roll_abs_median_deg=np.median(abs(tilt[..., 1]), axis=0).tolist(),
        roll_over_45_frames=(abs(tilt[..., 1]) > 45).sum(axis=0).tolist(),
        low_speed_patch_height_mm=[[float(np.percentile(low_heights[low[:, i], i] * 1000, q))
                                    for q in (5, 50, 95)] if low[:, i].any() else [] for i in range(2)],
        heel_excursion_mm=(np.ptp(marks[:, :, 0, 2], axis=0) * 1000).tolist(),
    )


def render(out, clip, faces, meshes, basis, floor):
    items = {name: body @ basis for name, body in meshes.items()}
    low = np.min([item.min(axis=(0, 1)) for item in items.values()], axis=0)
    high = np.max([item.max(axis=(0, 1)) for item in items.values()], axis=0)
    origin = (low + high) / 2
    origin[1] = floor
    directions = (np.eye(3), display.SIDE)
    center = np.array([display.CX, display.CY])
    limits = [np.maximum((p-center)/([display.W, display.H]-center-5), -(p-center)/(center-5)).max()
              for item in items.values() for direction in directions
              for p in [display.project((item-origin) @ direction, 1.)]]
    scale = min(225., 1. / max(limits))
    folders = {name: out / name for name in ('flow', 'comparison')}
    for folder in folders.values():
        folder.mkdir(exist_ok=True)
    files = {key: [] for key in folders}
    for i in range(len(clip['left_frames'])):
        rows = []
        for name, title in [('official', 'Official fit'), ('flow', 'Flow Matching + shoe markers')]:
            tiles = []
            centered = items[name][i] - origin
            for side, direction in zip(('Front', 'Side'), directions):
                bar = np.full((34, display.W, 3), 42, np.uint8)
                cv2.putText(bar, f'{title} / {side}', (15, 23), cv2.FONT_HERSHEY_SIMPLEX,
                            .53, (246,) * 3, 1, cv2.LINE_AA)
                tiles.append(np.vstack((bar, display.panel(centered @ direction, faces, scale))))
            rows.append(np.hstack(tiles))
        for key, frame in [('flow', rows[1]), ('comparison', np.vstack(rows))]:
            name = folders[key] / f'{i:03d}.jpg'
            assert cv2.imwrite(str(name), frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
            files[key].append(name)
    model_paths = read(OUTS / 'initialization_ablation_20261109/model_paths.json')
    ff = Path(model_paths['body_python']).parent
    encoder = previous.preview.module('foot_flow_encoder', RUN.parent / '2026-12-02_video003_v8h_temporal/encode.py')
    encoder.OUT = out
    time = np.array(clip['frame_times_s'])
    ticks = np.rint((time - time[0]) * 60000).astype(int)
    return {key: encoder.encode(ff, key, paths, ticks, round(clip['duration_s'] * 60000))
            for key, paths in files.items()}


spec = importlib.util.spec_from_file_location('foot_alignment', RUN.parent / '2026-12-11_robomocap_foot_alignment/check.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)


def rebuild(out, model, index, tag, render_video):
    base, short, action = previous.preview.CANDIDATES[index]
    clip, paths = previous.preview.choose_window(OUTS / base / 'data/actions' / short, action)
    assert clip == read(OUTS / 'robomocap_alternate_clip_20261211/verification.json')['candidates'][index]
    param, pelvis, betas, gender, clock = previous.load_motion(paths['motion'], clip)
    marker_path = ARCHIVE / f'{tag}_markers.npz'
    markers, _, valid = previous.marker_motion(marker_path, clock)
    assert np.isfinite(markers[:, :, :3]).all()
    model_path = previous.WEIGHTS / f'SMPLX_{gender.upper()}.npz'
    layer = smplx.SMPLX(str(model_path), gender=gender, num_betas=len(betas),
                       flat_hand_mean=True, use_pca=False).eval()
    feet = Feet(layer, param, betas)
    observed = flow_inputs(feet, paths, clock, read(paths['calibration'])['cameras'])
    official, baseline_joints, _ = feet.mesh()
    patches = official[:, feet.patches].mean(axis=3)
    np.testing.assert_allclose(patches, feet.forward(tensor(prior.matrix(feet.rotations[:, ANKLES]))).numpy(),
                               atol=3e-6, rtol=0)
    speed = np.linalg.norm(np.gradient(markers[:, :, :3], axis=0) / np.gradient(clock)[:, None, None, None], axis=-1)
    planted = valid & (speed.max(axis=2) < .18)
    blocked = heldout_indices(len(clock))
    attempts = {}
    angles = {}
    for name, keep in [('all', valid), ('blocked', valid & ~blocked[:, None])]:
        exposed = np.where(keep[..., None, None], markers, np.nan)
        target = interpolate_axes(exposed, keep, clock)
        seed = seed_ankles(feet, target)
        flow = proposal(model, feet, seed, pelvis, observed)
        recovered = {'geometry_seed': seed, 'flow_seed': seed @ prior.matrix(.33 * flow),
                     'geometry': fit(feet, seed, exposed, keep), 'flow': fit(feet, seed, exposed, keep, flow)}
        if name == 'all':
            angles = recovered
        score = valid & ~keep if name == 'blocked' else valid
        attempts[name] = {
            method: assess(real, markers, score, planted & score)
            for method, real in {'official': patches, **{k: feet.forward(tensor(v)).numpy() for k, v in recovered.items()}}.items()
        }
        if name == 'all':
            attempts[name]['prior_ankle_residual_deg_rms'] = np.rad2deg(np.sqrt(np.mean(np.sum((.33 * flow)**2, axis=-1), axis=0))).tolist()

    flow_mesh, flow_joints, flow_pose = feet.mesh(angles['flow'])
    _, _, geometry_pose = feet.mesh(angles['geometry'])
    dof = np.ones(21, dtype=bool)
    dof[np.array(ANKLES) - 1] = False
    assert np.array_equal(flow_pose.reshape(-1, 21, 3)[:, dof], param['body_pose'].reshape(-1, 21, 3)[:, dof])
    assert np.array_equal(geometry_pose.reshape(-1, 21, 3)[:, dof], param['body_pose'].reshape(-1, 21, 3)[:, dof])
    mask = np.ones(22, dtype=bool)
    mask[list(FOREFOOT)] = False
    np.testing.assert_allclose(flow_joints[:, mask], baseline_joints[:, mask], rtol=0, atol=1e-7)
    new_patches = flow_mesh[:, feet.patches].mean(axis=3)
    np.testing.assert_allclose(new_patches, feet.forward(tensor(angles['flow'])).numpy(), rtol=0, atol=3e-6)
    root_motion = prior.matrix(param['global_orient'])
    up = np.array([0., 0., 1.])
    side = root_motion[:, :, 0].mean(axis=0)
    right = display.unit(side - up * (side @ up))
    basis = np.stack((right, up, np.cross(right, up)), axis=1)
    floor = float(np.percentile(new_patches[..., 2].min(axis=2)[planted], 15))
    pose = out / 'regenerated.npz'
    np.savez_compressed(pose, **{**param, 'body_pose': flow_pose}, geometry_body_pose=geometry_pose,
                        betas=betas, pelvis=pelvis, frames=clip['left_frames'])
    training = read(STEREO / 'dataset.json')['sources']
    coverage = next((row['split'] for row in training if row['session'] == clip['session']), None)
    print(tag, {k: {n: d['roll_marker_mae_deg'] for n, d in v.items() if isinstance(d, dict)}
                for k, v in attempts.items()}, flush=True)
    report = dict(
        session=clip['session'], n=len(clock), duration_s=clip['duration_s'],
        frames=clip['left_frames'], blocked_frames=np.asarray(clip['left_frames'])[blocked].tolist(),
        trained_session_split=coverage, flow_context_source='frozen non-foot SMPL-X joints and calibrated projections',
        foot_masked_joints=ANKLES, marker_valid_frames=valid.sum(axis=0).tolist(),
        marker_low_speed_frames=planted.sum(axis=0).tolist(),
        unchanged_center_max_mm=float(np.max(np.linalg.norm(flow_joints[:, mask] - baseline_joints[:, mask], axis=-1)) * 1000),
        pelvis_vertical_range_mm=float(np.ptp(baseline_joints[:, 0, 2]) * 1000),
        invariant_nonankle_input=True, input_sha256={key: sha(paths[key]) for key in ('motion','times','cameras','calibration')},
        marker_sha256=sha(marker_path), smplx_model_sha256=sha(model_path), pose_sha256=sha(pose),
        mean_flow_difference_from_geometry_deg=np.rad2deg(np.linalg.norm(prior.vector(
            angles['geometry'].swapaxes(-1, -2) @ angles['flow']), axis=-1)).mean(axis=0).tolist(),
        metrics=attempts, display_floor_world_z_m=floor,
    )
    write(out / 'metrics.json', report)
    if render_video:
        report['videos'] = render(out, clip, layer.faces, {'official': official, 'flow': flow_mesh}, basis, floor)
        write(out / 'metrics.json', report)
    return report


def main(out, skip_render):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    path = STEREO / 'stereo_reprojection.pt'
    checksum = sha(path)
    assert checksum == read(STEREO / 'training.json')['trained']['stereo_reprojection']['weight_sha256']
    model = StereoVelocity()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['state_dict'])
    results = {}
    for i, tag in enumerate(SESSIONS):
        folder = out / tag
        folder.mkdir(exist_ok=True)
        results[tag] = rebuild(folder, model, i, tag, not skip_render)
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True))
    write(out / 'verification.json', dict(sessions=results, weights_sha256=checksum, execution_head=head,
                                        execution_worktree_dirty=dirty, skip_render=skip_render, exit_status=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--skip-render', action='store_true')
    args = parser.parse_args()
    main(args.out.resolve(), args.skip_render)
