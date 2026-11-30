"""Test right-arm point displacements with a matched fixed-center control."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT / 'outputs/video004_arm_position_sensitivity_20261130'
PREVIOUS = RUN.parent / '2026-11-30_video004_wilor_staged'
spec = spec_from_file_location('staged_reference', PREVIOUS / 'staged.py')
staged = module_from_spec(spec)
spec.loader.exec_module(staged)
whole, balance, prior = staged.whole, staged.balance, staged.prior
skin, proj, gate, src = staged.skin, staged.proj, staged.gate, staged.src
read, write, sha, mat, rv = staged.read, staged.write, staged.sha, staged.mat, staged.rv
unit = balance.audit.unit
KEY = 'v004_09'
POINT_LIMIT_M = .035
WRIST_TWIST_LIMIT_DEG = 38.
WRIST_SWING_LIMIT_DEG = 58.
MAX_EXTRA_ARM_ANGLE_DEG = 44.
PIXEL_LIMITS = {'arm_absolute_rmse': 12., 'arm_increase_rmse': 2.5, 'per_observation_increase': 5.}
ROLLS = tuple((u, e) for u in (-24, -12, -4, 0, 4, 12, 24)
              for e in (-16, -8, -3, 0, 3, 8, 16))
RNG_SEED = 73


def align(a, b):
    a, b = unit(a), unit(b)
    cross = np.cross(a, b)
    sine = np.linalg.norm(cross)
    if sine < 1e-10:
        assert a @ b > 0.
        return np.eye(3)
    return mat(cross * (np.arctan2(sine, a @ b) / sine))


class Arm:
    def __init__(self, fit, old):
        self.fit = fit
        self.old = old
        self.positions, self.world = prior.fk(old, fit.pack, fit.rest, fit.parents)
        self.upper, self.elbow, self.wrist = self.positions[[17, 19, 21]]
        self.a = np.linalg.norm(self.elbow - self.upper)
        self.b = np.linalg.norm(self.wrist - self.elbow)
        self.upper_axis, self.forearm_axis = fit.limb_axes[17], fit.axes[1]
        self.observed_arm = [i for i, p in enumerate(fit.points) if p['native_index'] in (19, 21)]
        assert len(self.observed_arm) == 2

    def centers(self, shift, swivel_deg):
        wrist = self.wrist + shift
        line = wrist - self.upper
        d = np.linalg.norm(line)
        if not abs(self.a - self.b) < d < self.a + self.b:
            return None
        axis = line / d
        along = (d*d + self.a*self.a - self.b*self.b) / (2*d)
        radius = np.sqrt(max(self.a*self.a - along*along, 0.))
        on_circle = self.upper + along * axis
        toward = self.elbow - on_circle
        toward = unit(toward - (axis @ toward) * axis)
        elbow = on_circle + radius * (mat(np.deg2rad(swivel_deg) * axis) @ toward)
        return elbow, wrist

    def prepare_pose(self, elbow, wrist):
        a = align(self.elbow - self.upper, elbow - self.upper) @ self.world[17]
        b = align(self.wrist - self.elbow, wrist - elbow) @ self.world[19]
        return a, b

    def pose(self, aligned, rolls):
        upper = aligned[0] @ mat(np.deg2rad(rolls[0]) * self.upper_axis)
        forearm = aligned[1] @ mat(np.deg2rad(rolls[1]) * self.forearm_axis)
        wrist = self.fit.targets[1]
        updated = self.old.copy()
        updated[16] = rv(self.world[int(self.fit.parents[17])].T @ upper)
        updated[18] = rv(upper.T @ forearm)
        updated[20] = rv(forearm.T @ wrist)
        return updated

    def pixels(self, elbow, wrist):
        xyz = np.array([elbow, wrist])
        xy = np.array([cam.world2camera(xyz @ t[:3, :3].T + t[:3, 3])
                       for cam, t in zip(self.fit.cameras, self.fit.transforms)])
        indices = sorted(self.observed_arm, key=lambda i: self.fit.points[i]['native_index'])
        observed = self.fit.xy[:, indices]
        return xy, np.linalg.norm(xy - observed, axis=-1)

    def triangulation(self, camera_data):
        indices = sorted(self.observed_arm, key=lambda i: self.fit.points[i]['native_index'])
        assert self.fit.valid[:, indices].all()
        origins = [-t[:3, :3].T @ t[:3, 3] for t in self.fit.transforms]
        directions = [proj.rays(self.fit.xy[i, indices], camera) @ transform[:3, :3]
                      for i, (camera, transform) in enumerate(zip(camera_data, self.fit.transforms))]
        results = {}
        for j, name in enumerate(('elbow', 'wrist')):
            left, right = [unit(x[j]) for x in directions]
            depth, *_ = np.linalg.lstsq(np.column_stack((left, -right)), origins[1] - origins[0], rcond=None)
            p, q = origins[0] + depth[0] * left, origins[1] + depth[1] * right
            results[name] = dict(midpoint_m=((p+q)/2).tolist(), ray_gap_mm=float(1000*np.linalg.norm(p-q)),
                                 convergence_deg=float(np.rad2deg(np.arccos(np.clip(left @ right, -1., 1.)))),
                                 positive_ray_depth=bool((depth > 0).all()))
        return results


def shape_score(row):
    right = row['surface']['right']
    edge = right['edges']
    # Cost uses the measured surface, including transfer of strain towards the elbow.
    return float(edge['twist_ramp']['stretch_p95_pct'] + .55 * edge['elbow']['stretch_p95_pct'] +
                 .40 * edge['upper_arm']['stretch_p95_pct'] + .10 * right['local_intersections'])


def point_proposals():
    rng = np.random.default_rng(RNG_SEED)
    proposals = [(np.zeros(3), angle) for angle in (-13., -8., -4., -2., -1., 0., 1., 2., 4., 8., 13.)]
    for step in (2., 5., 8., 16., 26.):
        for direction in np.vstack((np.eye(3), -np.eye(3))):
            for angle in (-8., 0., 8.):
                proposals.append((step/1000 * direction, angle))
    for _ in range(85):
        proposals.append((rng.uniform(-.025, .025, size=3), float(rng.uniform(-13., 13.))))
    return proposals


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    old = read(PREVIOUS / 'evidence/results.json')
    cases, fits = gate.inputs()
    assert fits == old['body_fits']
    case = cases[KEY]
    body, pack, views = case['body'], case['pack'], case['views']
    obs = read(gate.RUN / 'evidence/inputs.json')
    samples = read(gate.RUN / 'evidence/hands.json')['samples'][KEY]
    ref = read(prior.ANGLE / 'evidence/results.json')['cases'][KEY]
    model, Camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    src.OUT, prior.OUT, proj.RUN = gate.OUT, OUT, RUN
    template = layer.v_template.numpy().astype(float)
    rest = (layer.J_regressor @ layer.v_template).numpy().astype(float)
    weights, parents = layer.lbs_weights.numpy().astype(float), layer.parents.numpy()
    faces = np.asarray(model.face, np.int32)
    means = layer.pose_mean.numpy().reshape(-1, 3)[25:]
    zero = np.zeros((53, 3), np.float32)
    zero[23:] = -means
    _, rest_hand = src.mesh(layer, zero, dict(betas=np.zeros(10), global0=np.zeros(3)))
    _, world0 = prior.fk(body, pack, rest, parents)
    native, sources = src.attach(body, layer, means, rest_hand, views,
                                 gate.receipts_for_attachment(KEY, samples), KEY, world0)
    _, native_world = prior.fk(native, pack, rest, parents)
    targets = {i: native_world[20 + i] for i in (0, 1)}
    cameras = gate.cameras()
    assert [sha(p) for p in cameras] == old['cameras'] == obs['cameras']
    fit = balance.Balance(case, rest, parents, [Camera(p) for p in cameras], native, targets, (0, 1))
    obj = old['cases'][KEY]['obj']
    path = staged.OUT / 'export' / obj['name']
    assert sha(path) == obj['sha256']
    old_mesh, old_faces = src.load_obj(path)
    ref_path = prior.PREVIOUS / ref['obj']['name']
    assert sha(ref_path) == ref['obj']['sha256']
    reference, ref_faces = src.load_obj(ref_path)
    assert np.array_equal(old_faces, faces) and np.array_equal(ref_faces, faces)
    pose_path = staged.OUT / f'{KEY}_pose.npz'
    with np.load(pose_path) as z:
        old_pose = z['joint']
    assert np.max(np.abs(staged.skinned(layer, fit, old_pose, template, weights) - old_mesh)) < 1e-8
    arm = Arm(fit, old_pose)
    baseline_uv, baseline_err = arm.pixels(arm.elbow, arm.wrist)
    baseline_arm_rmse = np.sqrt(np.mean(baseline_err**2))
    masks = balance.regions(fit, template, weights, faces)
    baseline = balance.evaluate(fit, old_mesh, old_pose, reference, masks)
    baseline.update(right_arm_rmse_px=float(baseline_arm_rmse), arm_px=baseline_uv.tolist(),
                    arm_error_px=baseline_err.tolist(), shape_cost=shape_score(baseline))

    def pose_checks(p):
        if max(prior.angle(mat(p[i]) @ mat(old_pose[i]).T) for i in (16, 18)) > MAX_EXTRA_ARM_ANGLE_DEG:
            return None
        wrist_twist, wrist_swing = balance.split_rotation(mat(p[20]) @ fit.base_local[20].T, fit.axes[1])
        if abs(np.rad2deg(wrist_twist)) > WRIST_TWIST_LIMIT_DEG or np.rad2deg(np.linalg.norm(wrist_swing)) > WRIST_SWING_LIMIT_DEG:
            return None
        change = np.linalg.norm(p[[16,18,20]] - old_pose[[16,18,20]])
        return change

    # Pre-rank roll combinations using joint rotations, then compare actual surfaces.
    def roll_proposals(shift, swivel, arm_rmse, fixed):
        elbow, wrist = arm.centers(shift, swivel)
        aligned = arm.prepare_pose(elbow, wrist)
        ranked = []
        for rolls in ROLLS:
            pose = arm.pose(aligned, rolls)
            change = pose_checks(pose)
            if change is None:
                continue
            twist, swing = balance.split_rotation(fit.base_local[18].T @ mat(pose[18]), fit.axes[1])
            # Keep multiple trade-offs, including a small change from the previous arm.
            merit = abs(np.rad2deg(twist)) + .60 * np.rad2deg(np.linalg.norm(swing)) + 11 * change + 2 * arm_rmse
            ranked.append((merit, change, rolls, pose))
        if fixed:
            return ranked
        best = sorted(ranked, key=lambda q: q[0])[:2]
        if ranked:
            closest = min(ranked, key=lambda q:q[1])
            if not any(closest[2] == item[2] for item in best):
                best.append(closest)
        point_only = next((q for q in ranked if q[2] == (0, 0)), None)
        if point_only is not None and not any(q[2] == (0, 0) for q in best):
            best.append(point_only)
        return best

    results = []
    count = dict(point_proposals=0, reachable_inside_pixel_limits=0, evaluated=0)
    for shift, swivel in point_proposals():
        count['point_proposals'] += 1
        if np.linalg.norm(shift) > POINT_LIMIT_M:
            continue
        centers = arm.centers(shift, swivel)
        if centers is None:
            continue
        elbow, wrist = centers
        drift = np.linalg.norm([elbow - arm.elbow, wrist - arm.wrist], axis=1)
        if drift.max() > POINT_LIMIT_M:
            continue
        uv, errors = arm.pixels(elbow, wrist)
        max_increase = float((errors - baseline_err).max())
        arm_rmse = float(np.sqrt(np.mean(errors**2)))
        if (arm_rmse > min(PIXEL_LIMITS['arm_absolute_rmse'], baseline_arm_rmse + PIXEL_LIMITS['arm_increase_rmse'])
                or max_increase > PIXEL_LIMITS['per_observation_increase']):
            continue
        count['reachable_inside_pixel_limits'] += 1
        fixed = bool(drift.max() < 1e-7)
        for _, _, rolls, pose in roll_proposals(shift, swivel, arm_rmse, fixed):
            landmarks, _ = prior.fk(pose, pack, rest, parents)
            assert np.max(np.abs(landmarks[[19,21]] - centers)) < 1e-8
            assert np.max(np.abs(np.delete(landmarks-arm.positions, [19,21], axis=0))) < 1e-8
            mesh = staged.skinned(layer, fit, pose, template, weights)
            r = balance.evaluate(fit, mesh, pose, reference, masks)
            r.update(fixed_centers=fixed, elbow_mm=(1000*(elbow-arm.elbow)).tolist(),
                     wrist_mm=(1000*shift).tolist(), shift_norm_mm=(1000*drift).tolist(), swivel_deg=swivel,
                     rolls_deg=rolls, right_arm_rmse_px=arm_rmse, arm_px=uv.tolist(), arm_error_px=errors.tolist(),
                     max_eye_error_increase_px=max_increase)
            r['shape_cost'] = shape_score(r)
            r['score'] = r['shape_cost'] + 2.3 * max(arm_rmse - baseline_arm_rmse, 0.)
            count['evaluated'] += 1
            old_right, new_right = baseline['surface']['right'], r['surface']['right']
            r['eligible'] = (new_right['local_intersections'] <= old_right['local_intersections'] and
                             new_right['edges']['elbow']['stretch_p95_pct'] <=
                             old_right['edges']['elbow']['stretch_p95_pct'] + 2. and
                             new_right['edges']['upper_arm']['stretch_p95_pct'] <=
                             old_right['edges']['upper_arm']['stretch_p95_pct'] + 5.)
            results.append((r, pose, mesh))
    initial = (dict(baseline, eligible=True, fixed_centers=True, score=baseline['shape_cost']),
               old_pose, old_mesh)
    fixed = [initial, *[q for q in results if q[0]['fixed_centers'] and q[0]['eligible']]]
    moved_trials = [q for q in results if not q[0]['fixed_centers']]
    moved = [q for q in moved_trials if q[0]['eligible']]
    assert moved_trials, count
    fixed_result, fixed_pose, fixed_mesh = min(fixed, key=lambda q:q[0]['score'])
    selected, pose, mesh = min(moved or moved_trials, key=lambda q:q[0]['score'])
    count['eligible_moved'] = len(moved)
    count['eligible_fixed'] = len(fixed)
    print('baseline / fixed / move')
    for r in (baseline, fixed_result, selected):
        print(r['shape_cost'], r['right_arm_rmse_px'], r.get('shift_norm_mm'),
              {group: r['surface']['right']['edges'][group]['stretch_p95_pct']
               for group in ('twist_ramp','forearm','upper_arm','elbow')}, r['surface']['right']['local_intersections'])
    print(count, flush=True)
    assert max(selected['landmarks']['wrist_target_error_deg'].values()) < .001
    assert np.array_equal(pose[23:], old_pose[23:]) and np.array_equal(pose[19], old_pose[19])
    labels = np.zeros(len(faces), np.uint8)
    parts = proj.groups(layer, faces)
    for i, token in enumerate(('head','L_hand','R_hand'), 1):
        labels[parts == token] = i
    (OUT/'export').mkdir(exist_ok=True)
    camera_data = list(map(read, cameras))
    render = prior.export(KEY, {'previous': old_mesh, 'fixed points': fixed_mesh, 'joint fit': mesh},
                          faces, world0[0], labels, views, obs['cases'][KEY]['images'], camera_data, {})
    np.savez_compressed(OUT / (KEY + '_pose.npz'), **pack, joint=pose, fixed=fixed_pose)
    archive = OUT / 'video004_09_arm_position_OBJ.zip'
    name = render['obj']['name']
    with ZipFile(archive,'x',ZIP_DEFLATED) as z:
        z.write(OUT/'export'/name,name)
    with ZipFile(archive) as z:
        assert z.testzip() is None and z.namelist()==[name]
        assert sha256(z.read(name)).hexdigest()==render['obj']['sha256']
    summaries = [dict(eligible=r['eligible'],fixed_centers=r['fixed_centers'],score=r['score'],
                      right_arm_rmse_px=r['right_arm_rmse_px'],shift_norm_mm=r['shift_norm_mm'],
                      right=r['surface']['right']) for r, _, _ in results]
    write(RUN/'evidence/results.json',dict(frame=KEY, previous=baseline, fixed=fixed_result, selected=selected,
          counts=count, trials=summaries, source_pose_sha256=sha(pose_path), source_obj_sha256=sha(path),
          reference_obj_sha256=sha(ref_path), cameras=obs['cameras'], sources=sources,
          independent_stereo_points=arm.triangulation(camera_data),
          point_before_m=dict(elbow=arm.elbow.tolist(), wrist=arm.wrist.tolist()),
          point_limit_m=POINT_LIMIT_M,pixel_limits=PIXEL_LIMITS, seed=RNG_SEED,
          wrist_limits_deg=[WRIST_TWIST_LIMIT_DEG,WRIST_SWING_LIMIT_DEG],
          archive=dict(name=archive.name,sha256=sha(archive)), **render,exit_status=0))


if __name__ == '__main__':
    main()
