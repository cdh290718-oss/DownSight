"""Limit axial forearm rotation while maintaining the WiLoR camera-frame wrist target."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
from scipy.optimize import least_squares
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT / 'outputs/video004_arm_rotation_balance_20261130'
PRIOR = RUN.parent / '2026-11-30_video34_wilor_wrist_joint_fit'
spec = spec_from_file_location('prior_joint_fit', PRIOR / 'fit.py')
prior = module_from_spec(spec)
spec.loader.exec_module(prior)
proj, skin, src, gate, audit = prior.proj, prior.skin, prior.src, prior.gate, prior.audit
PRIOR_OUT = prior.OUT
prior.OUT = OUT
mat, rv, read, write, sha = prior.mat, prior.rv, prior.read, prior.write, prior.sha

FRAMES = {'v004_07': (0,), 'v004_09': (0, 1)}
CAPS = (2.75, 4., 5.25, 6.5, 7.75)  # Maximum axial rotation in degrees per cm of the ramp.
JOINTS = (*prior.SPINE, 13, 14, 16, 17, 18, 19)
WRIST_TWIST_PREFERRED_DEG = 25.
WRIST_SWING_PREFERRED_DEG = 50.
# Each limit bounds incremental rotation relative to the original body fit.
LIMITS_DEG = {'spine': (10., 10.), 'collar': (18., 18.),
              'upper': (125., 38.), 'forearm': (None, 110.)}


def swing_basis(axis):
    axis = audit.unit(axis)
    ref = np.eye(3)[np.argmin(np.abs(axis))]
    second = audit.unit(np.cross(axis, ref))
    return np.column_stack([axis, second, np.cross(axis, second)])


def split_rotation(rotation, axis):
    _, twist, swing = audit.angle_decomposition(np.eye(3), rotation, axis)
    return rv(twist) @ axis, rv(swing)


def ramp_cm(length_m):
    start_mm = min(skin.DISTRIBUTE_FRACTION * length_m * 1000,
                   length_m * 1000 - skin.ELBOW_CLEARANCE_MM)
    return (start_mm - 23 + skin.ROLL_END_MM) / 10


def geometry_edges(faces):
    return np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]),
                             axis=1), axis=0)


def edge_stats(edges, before, after):
    a, b = edges.T
    old = np.linalg.norm(before[a] - before[b], axis=1)
    new = np.linalg.norm(after[a] - after[b], axis=1)
    relative = 100 * (new / old - 1)
    return dict(edge_count=len(edges), stretch_p95_pct=float(np.quantile(relative, .95)),
                absolute_change_p95_pct=float(np.quantile(np.abs(relative), .95)),
                mean_excess_over_15_pct_squared=float(np.mean(np.maximum(np.abs(relative) - 15, 0) ** 2)))


class Balance(prior.Fit):
    def __init__(self, case, rest, parents, cameras, detected, targets, sides):
        super().__init__(case, rest, parents, cameras, detected, targets, sides)
        self.limb_axes = {18 + i: self.axes[i] for i in range(2)}
        self.limb_axes.update({16 + i: audit.unit(rest[18 + i] - rest[16 + i]) for i in range(2)})
        self.bases = {j: swing_basis(axis) for j, axis in self.limb_axes.items()}
        self.ramps = [ramp_cm(np.linalg.norm(rest[20 + i] - rest[18 + i])) for i in range(2)]

    def apply(self, x):
        pose = self.pose.copy()
        for j, increment in zip(JOINTS, x.reshape(-1, 3)):
            if j in self.limb_axes:
                axis, second, third = self.bases[j].T
                twist, s1, s2 = increment
                rotation = mat(s1 * second + s2 * third) @ mat(twist * axis)
            else:
                rotation = mat(increment)
            pose[j - 1] = rv(self.base_local[j - 1] @ rotation)
        return self.attach_targets(pose)

    def attach_targets(self, pose):
        joints, world = prior.fk(pose, self.pack, self.rest, self.parents)
        for side, target in self.targets.items():
            pose[19 + side] = rv(world[18 + side].T @ target)
        return pose, joints

    def inverse(self, pose):
        coords = []
        for j in JOINTS:
            relative = self.base_local[j - 1].T @ mat(pose[j - 1])
            if j in self.limb_axes:
                twist, swing = split_rotation(relative, self.limb_axes[j])
                coords.extend((twist, *(swing @ self.bases[j][:, 1:])))
            else:
                coords.extend(rv(relative))
        return np.array(coords)

    def residual_balance(self, x, upper_preference):
        pose, joints = self.apply(x)
        uv, depth = self.observations(joints)
        errors = uv - self.xy
        norm = np.linalg.norm(errors, axis=-1)
        large = norm > prior.HUBER
        errors[large] *= (np.sqrt(prior.HUBER * (2 * norm[large] - prior.HUBER)) / norm[large])[:, None]
        residuals = []
        for group, mask in self.groups.items():
            valid = self.valid[:, mask]
            count = valid.sum(axis=0).clip(min=1)
            # Preserve the stereo wrist centers while the rest of the arm chain adjusts.
            importance = {'body': 2., 'shoulder': 1., 'wrist': 4.}[group]
            weight = np.sqrt(importance / (count * max(int(valid.any(axis=0).sum()), 1)))
            residuals.append((errors[:, mask] * weight[None, :, None])[valid].ravel())
        residuals.extend([8 * (joints[15] - self.head) / prior.HEAD_SCALE_M,
                         8000 * np.maximum(prior.MIN_DEPTH_M - depth[:, self.valid.any(axis=0)], 0).ravel()])
        for j, delta in zip(JOINTS, x.reshape(-1, 3)):
            if j in (16, 17):
                residuals.append(np.array([7., 16., 16.]) * delta)
                residuals.append(np.array([28 * max(abs(delta[0]) - np.deg2rad(upper_preference), 0.)]))
            elif j in (18, 19):
                # Twist over a shorter skinning ramp increases the shear cost.
                residuals.append(np.array([85 / self.ramps[j - 18], 8., 8.]) * delta)
            else:
                residuals.append((18. if j in prior.SPINE else 16.) * delta)
        for i in self.sides:
            relative = mat(pose[19 + i]) @ self.base_local[19 + i].T
            twist, swing = split_rotation(relative, self.axes[i])
            swing_angle = np.linalg.norm(swing)
            # Adult comfort varies. These are fitting priors on change from the D v3 wrist.
            residuals.append(np.array([12 * twist, 7 * swing_angle,
                85 * max(abs(twist) - np.deg2rad(WRIST_TWIST_PREFERRED_DEG), 0.),
                35 * max(swing_angle - np.deg2rad(WRIST_SWING_PREFERRED_DEG), 0.)]))
        return np.concatenate(residuals)

    def optimize(self, old_pose, cap, upper_preference):
        limit = []
        for j in JOINTS:
            if j in (18, 19):
                limit.extend((cap[j - 18] * self.ramps[j - 18], LIMITS_DEG['forearm'][1], LIMITS_DEG['forearm'][1]))
            elif j in (16, 17):
                twist, swing = LIMITS_DEG['upper']
                limit.extend((twist, swing, swing))
            else:
                group = 'spine' if j in prior.SPINE else 'collar'
                limit.extend([LIMITS_DEG[group][0]] * 3)
        limit = np.deg2rad(limit)
        starts = [np.zeros_like(limit), np.clip(self.inverse(old_pose), -.995 * limit, .995 * limit)]
        for signs in product((-1, 1), repeat=len(self.sides)):
            x = starts[1].copy()
            for i, sign in zip(self.sides, signs):
                x[3 * JOINTS.index(16 + i)] = sign * np.deg2rad(85.)
            starts.append(x)
        trials = [least_squares(self.residual_balance, x, bounds=(-limit, limit), max_nfev=160,
                               args=(upper_preference,), ftol=2e-7, xtol=2e-7, gtol=2e-7) for x in starts]
        viable = [x for x in trials if x.status >= 0 and np.isfinite(x.cost)]
        return sorted(viable, key=lambda x: x.cost), trials

    def angles(self, pose):
        active = {}
        for i in self.sides:
            upper, elbow, wrist = 16 + i, 18 + i, 20 + i
            arm_twist, arm_swing = split_rotation(self.base_local[upper - 1].T @ mat(pose[upper - 1]),
                                                 self.limb_axes[upper])
            twist, swing = split_rotation(self.base_local[elbow - 1].T @ mat(pose[elbow - 1]), self.axes[i])
            wrist_delta = mat(pose[wrist - 1]) @ self.base_local[wrist - 1].T
            wrist_twist, wrist_swing = split_rotation(wrist_delta, self.axes[i])
            active[src.SIDES[i]] = dict(upper_twist_deg=float(np.rad2deg(arm_twist)),
                upper_swing_deg=float(np.rad2deg(np.linalg.norm(arm_swing))),
                forearm_twist_deg=float(np.rad2deg(twist)), forearm_swing_deg=float(np.rad2deg(np.linalg.norm(swing))),
                forearm_twist_deg_per_cm=float(abs(np.rad2deg(twist)) / self.ramps[i]),
                wrist_twist_deg=float(np.rad2deg(wrist_twist)),
                wrist_swing_deg=float(np.rad2deg(np.linalg.norm(wrist_swing))),
                collar_delta_deg=prior.angle(mat(pose[12 + i]) @ self.base_local[12 + i].T))
        return active


def regions(fit, template, weights, faces):
    edges = geometry_edges(faces)
    result = {}
    for i in fit.sides:
        e, w, u = 18 + i, 20 + i, 16 + i
        axis = fit.axes[i]
        alpha = (template - fit.rest[w]) @ axis
        _, blend, roll, _ = skin.weights_at_wrist(template, fit.rest, weights, i)
        middle = (roll > .1) & (roll < .9) & (blend > .8)
        upper_axis = fit.limb_axes[u]
        along_upper = (template - fit.rest[u]) @ upper_axis
        upper_len = np.linalg.norm(fit.rest[e] - fit.rest[u])
        upper = ((along_upper > .035) & (along_upper < upper_len + .035) &
                 (weights[:, u] + weights[:, e] > .75))
        length = np.linalg.norm(fit.rest[e] - fit.rest[w])
        forearm = (alpha > -length) & (alpha < -0.012) & (weights[:, e] + weights[:, w] > .78)
        elbow = (np.linalg.norm(template - fit.rest[e], axis=1) < .060) & upper
        cuts = {name: audit.section(template, faces, fit.rest[w], axis, offset)
                for name, offset in (('wrist', 0), ('elbow', -length * 1000))}
        result[src.SIDES[i]] = dict(edges={name: edges[mask[edges].all(1)]
            for name, mask in (('twist_ramp', middle), ('forearm', forearm), ('upper_arm', upper), ('elbow', elbow))},
            cuts=cuts, faces=faces[(upper | forearm | (blend > .25))[faces].all(1)])
    return result


def geometry(mesh, reference, masks):
    return {side: dict(edges={name: edge_stats(edges, reference, mesh) for name, edges in r['edges'].items()},
                       sections={name: audit.metrics(audit.contour(mesh, cut))
                                 for name, cut in r['cuts'].items()},
                       local_intersections=len(skin.self_intersections(mesh, r['faces'])))
            for side, r in masks.items()}


def evaluate(fit, mesh, pose, reference, masks):
    score = fit.measure(pose)
    changes = fit.angles(pose)
    metrics = geometry(mesh, reference, masks)
    return dict(angles=changes, landmarks=score, surface=metrics)


def selection_score(item):
    # Wrist and body reprojection share the score with edge strain across both arm segments.
    weights = {'forearm': 1., 'upper_arm': 1., 'elbow': 1.}
    score = item['landmarks']
    mesh_error = sum(weights[region] * m['mean_excess_over_15_pct_squared'] for hand in item['surface'].values()
                     for region, m in hand['edges'].items() if region in weights)
    intersections = sum(hand['local_intersections'] for hand in item['surface'].values())
    return float(score['rmse_px'] + .3 * score['wrist_rmse_px'] + .075 * mesh_error + .5 * intersections)


def interpolate(fit, old, new, fraction):
    ids = np.array(JOINTS) - 1
    start, target = mat(old[ids]), mat(new[ids])
    pose = old.copy()
    pose[ids] = rv(start @ mat(fraction * rv(np.swapaxes(start, -2, -1) @ target)))
    return fit.attach_targets(pose)[0]


def transfer_to_wrist(fit, source, degrees):
    pose = source.copy()
    for i, amount in zip(fit.sides, degrees):
        elbow = 18 + i
        current = mat(source[elbow - 1])
        twist, _ = split_rotation(fit.base_local[elbow - 1].T @ current, fit.axes[i])
        pose[elbow - 1] = rv(current @ mat(-np.sign(twist) * np.deg2rad(amount) * fit.axes[i]))
    return fit.attach_targets(pose)[0]


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    probe = 'probe' in sys.argv[1:]
    cases, fits = gate.inputs()
    prev = read(PRIOR / 'evidence/results.json')
    assert fits == prev['body_fits']
    fallback = read(prior.ANGLE / 'evidence/results.json')['cases']
    samples = read(gate.RUN / 'evidence/hands.json')['samples']
    images = read(gate.RUN / 'evidence/inputs.json')['cases']
    model, Camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    src.OUT = gate.OUT
    proj.RUN = RUN
    template = layer.v_template.numpy().astype(float)
    rest = (layer.J_regressor @ layer.v_template).numpy().astype(float)
    parents = layer.parents.numpy()
    weights = layer.lbs_weights.numpy().astype(float)
    faces = np.asarray(model.face, np.int32)
    parts = proj.groups(layer, faces)
    labels = np.zeros(len(faces), np.uint8)
    for i, name in enumerate(('head', 'L_hand', 'R_hand'), 1):
        labels[parts == name] = i
    means = layer.pose_mean.numpy().reshape(-1, 3)[25:]
    neutral = np.zeros((53, 3), np.float32)
    neutral[23:] = -means
    _, rest_hand = src.mesh(layer, neutral, dict(betas=np.zeros(10), global0=np.zeros(3)))
    cameras = gate.cameras()
    assert [sha(p) for p in cameras] == prev['cameras']
    camera_models = [Camera(p) for p in cameras]
    camera_data = list(map(read, cameras))
    (OUT / 'export').mkdir(exist_ok=True)
    results, grids = {}, {}
    for key, sides in FRAMES.items():
        case = cases[key]
        body, pack, views = case['body'], case['pack'], case['views']
        _, world = prior.fk(body, pack, rest, parents)
        native, receipts = src.attach(body, layer, means, rest_hand, views,
                                      gate.receipts_for_attachment(key, samples[key]), key, world)
        _, native_world = prior.fk(native, pack, rest, parents)
        targets = {i: native_world[20 + i] for i in sides}
        assert tuple(i for i, side in enumerate(src.SIDES) if side in receipts and receipts[side]['source'] != 'D v3') == sides
        fit = Balance(case, rest, parents, camera_models, native, targets, sides)
        previous_path = PRIOR_OUT / 'export' / prev['cases'][key]['obj']['name']
        reference_path = prior.PREVIOUS / fallback[key]['obj']['name']
        assert sha(previous_path) == prev['cases'][key]['obj']['sha256']
        assert sha(reference_path) == fallback[key]['obj']['sha256']
        before, f0 = src.load_obj(previous_path)
        reference, f1 = src.load_obj(reference_path)
        assert np.array_equal(f0, faces) and np.array_equal(f1, faces)
        pose_path = PRIOR_OUT / f'{key}_pose.npz'
        with np.load(pose_path) as saved:
            old = saved['joint']
        _, mesh, _, _ = prior.smooth_skin(layer, fit, old, template, weights)
        assert np.max(np.abs(mesh - before)) < 1e-8
        masks = regions(fit, template, weights, faces)
        baseline = evaluate(fit, before, old, reference, masks)
        print(key, 'baseline', selection_score(baseline), flush=True)
        candidates = []
        attempts = {}
        settings = [((cap, cap), 65.) for cap in CAPS]
        if len(sides) == 2:
            settings.extend([((left, right), 65.) for left, right in ((2.75, 6.5), (4., 7.75), (5.25, 7.75))])
            settings.extend([((cap, cap), 85.) for cap in (5.25, 6.5, 7.75)])
        for cap, upper_preference in settings:
            viable, trials = fit.optimize(old, cap, upper_preference)
            attempts[f'{cap} {upper_preference}'] = [dict(status=int(t.status), cost=float(t.cost), evaluations=int(t.nfev)) for t in trials]
            distinct = []
            for trial in viable:
                if any(np.linalg.norm(previous - trial.x) < .08 for previous in distinct):
                    continue
                distinct.append(trial.x)
                pose, joints = fit.apply(trial.x)
                _, depth = fit.observations(joints)
                if (depth[:, fit.valid.any(axis=0)] < prior.MIN_DEPTH_M).any():
                    continue
                _, mesh, _, _ = prior.smooth_skin(layer, fit, pose, template, weights)
                evaluated = evaluate(fit, mesh, pose, reference, masks)
                evaluated.update(cap_deg_per_cm=cap, upper_preferred_deg=upper_preference, objective=float(2 * trial.cost),
                                 optimizer_status=int(trial.status))
                score = selection_score(evaluated)
                evaluated['selection_score'] = score
                candidates.append((score, evaluated, pose, mesh))
                print(key, 'cap', cap, 'rank', round(score, 3),
                      'upper prior', upper_preference, 'pixel', round(evaluated['landmarks']['rmse_px'], 2),
                      'angles', {s: [round(a[p], 1) for p in ('upper_twist_deg', 'forearm_twist_deg', 'wrist_twist_deg', 'wrist_swing_deg')]
                                for s, a in evaluated['angles'].items()},
                      'mesh', {s: [*[round(a['edges'][r]['stretch_p95_pct'], 1) for r in ('twist_ramp', 'forearm', 'upper_arm', 'elbow')],
                                   a['local_intersections'],
                                   *[round(a['sections'][r]['equivalent_diameter_mm'],1) for r in ('wrist','elbow')]]
                               for s, a in evaluated['surface'].items()}, flush=True)
        assert candidates
        if len(sides) == 2:
            original_candidates = sorted(candidates, key=lambda entry: entry[0])[:5]
            for _, parent, trial_pose, _ in original_candidates:
                for fraction in (.15, .30, .45, .60):
                    pose = interpolate(fit, old, trial_pose, fraction)
                    _, mesh, _, _ = prior.smooth_skin(layer, fit, pose, template, weights)
                    evaluated = evaluate(fit, mesh, pose, reference, masks)
                    evaluated.update(parent_cap_deg_per_cm=parent['cap_deg_per_cm'], interpolation_fraction=fraction)
                    score = selection_score(evaluated)
                    evaluated['selection_score'] = score
                    candidates.append((score, evaluated, pose, mesh))
                    print(key, 'interpolate', parent['cap_deg_per_cm'], fraction, 'rank', round(score, 3),
                          {s: (round(a['edges']['twist_ramp']['stretch_p95_pct'], 1),
                               round(a['edges']['elbow']['stretch_p95_pct'], 1), a['local_intersections'])
                           for s, a in evaluated['surface'].items()}, flush=True)
            seeds = [(dict(), old)]
            seeds.extend((evaluation, pose) for _, evaluation, pose, _ in
                         sorted(candidates, key=lambda entry: entry[0])[:5])
            for parent, source in seeds:
                for transfer in ((10, 10), (20, 20), (30, 30), (20, 10), (10, 20), (10, 30), (20, 30)):
                    pose = transfer_to_wrist(fit, source, transfer)
                    changes = fit.angles(pose)
                    if any(abs(item['wrist_twist_deg']) > 42 for item in changes.values()):
                        continue
                    _, mesh, _, _ = prior.smooth_skin(layer, fit, pose, template, weights)
                    evaluated = evaluate(fit, mesh, pose, reference, masks)
                    evaluated.update(transfer_to_wrist_deg=transfer,
                                     parent_cap_deg_per_cm=parent.get('parent_cap_deg_per_cm'),
                                     interpolation_fraction=parent.get('interpolation_fraction'))
                    score = selection_score(evaluated)
                    evaluated['selection_score'] = score
                    candidates.append((score, evaluated, pose, mesh))
        if probe:
            continue
        acceptable = [entry for entry in candidates if all(
            entry[1]['surface'][side]['local_intersections'] <= baseline['surface'][side]['local_intersections']
            and entry[1]['angles'][side]['forearm_twist_deg_per_cm'] < baseline['angles'][side]['forearm_twist_deg_per_cm']
            for side in baseline['angles'])]
        improved_each_side = [entry for entry in acceptable if all(
            entry[1]['surface'][side]['edges']['twist_ramp']['stretch_p95_pct'] <
            baseline['surface'][side]['edges']['twist_ramp']['stretch_p95_pct'] for side in baseline['angles'])]
        if improved_each_side:
            acceptable = improved_each_side
        score, selected, pose, mesh = min(acceptable, key=lambda entry: entry[0])
        assert score < selection_score(baseline)
        assert max(selected['landmarks']['wrist_target_error_deg'].values()) < .001
        if 'cap_deg_per_cm' in selected:
            assert all(selected['angles'][src.SIDES[i]]['forearm_twist_deg_per_cm'] <= selected['cap_deg_per_cm'][i] + 1e-6
                       for i in sides)
        assert np.array_equal(pose[23:], old[23:])
        for i in set(range(2)) - targets.keys():
            assert np.array_equal(pose[19 + i], body[19 + i])
        export = prior.export(key, {'previous': before, 'joint fit': mesh}, faces, world[0],
                              labels, views, images[key]['images'], camera_data, grids)
        np.savez_compressed(OUT / f'{key}_pose.npz', **pack, joint=pose)
        results[key] = dict(previous=baseline, selected=selected, optimizer=attempts,
                            candidates=[e for _, e, _, _ in candidates], input_pose_sha256=sha(pose_path),
                            input_obj_sha256=sha(previous_path), reference_obj_sha256=sha(reference_path),
                            wiLor_sources=receipts, ramp_cm=fit.ramps, **export)
    if probe:
        return
    archive = OUT / 'video004_07_09_rotation_balance_OBJ.zip'
    with ZipFile(archive, 'x', ZIP_DEFLATED) as z:
        for record in results.values():
            name = record['obj']['name']
            z.write(OUT / 'export' / name, name)
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist()) == len(results)
        assert all(sha256(z.read(r['obj']['name'])).hexdigest() == r['obj']['sha256'] for r in results.values())
    write(RUN / 'evidence/results.json', dict(cases=results, body_fits=fits, cameras=prev['cameras'],
          caps_deg_per_cm=CAPS, bounds_deg=LIMITS_DEG, wrist_preferences_deg=[WRIST_TWIST_PREFERRED_DEG,
          WRIST_SWING_PREFERRED_DEG], archive=dict(name=archive.name, sha256=sha(archive)), exit_status=0))


if __name__ == '__main__':
    main()
