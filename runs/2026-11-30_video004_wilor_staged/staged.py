"""Increase the active kinematic chain from wrist to full body and audit each fit."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
from scipy.optimize import least_squares
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT / 'outputs/video004_wilor_staged_20261130'
PREVIOUS = RUN.parent / '2026-11-30_video004_wilor_fullbody'
spec = spec_from_file_location('fullbody_fit_reference', PREVIOUS / 'fullbody.py')
whole = module_from_spec(spec)
spec.loader.exec_module(whole)
balance, prior, skin, proj = whole.balance, whole.prior, whole.skin, whole.proj
gate, src, mat, rv = whole.gate, whole.src, whole.mat, whole.rv
read, write, sha = whole.read, whole.write, whole.sha

STAGES = ('wrist', 'forearm', 'shoulder', 'full body')
BODY_COUNT = whole.UPPER_COUNT + len(whole.EXTRA) * 3 + 6
TWIST_DEG = 34.
SWING_DEG = 58.
CAPS = (4., 6., 8.)
CONTINUATION_CAPS = (8.5, 9., 9.25)
ANGLE_WEIGHT = 85.
ANGLE_GOAL_DEG = 3.
# Limit shifts in number of pixels relative to the previous full-body fit.
BODY_SLACK_PX = .85
WRIST_SLACK_PX = 1.5


class StagedFit(whole.WholeBody):
    def attach_targets(self, pose):
        # Stage fits use an explicit orientation residual and a bounded local wrist.
        return pose, prior.fk(pose, self.pack, self.rest, self.parents)[0]

    def apply(self, x):
        pose, joints = super().apply(x[:BODY_COUNT])
        for i, (twist, swing_y, swing_z) in zip(self.sides, x[BODY_COUNT:].reshape(-1, 3)):
            axis, y, z = self.bases[18 + i].T
            swing = swing_y * y + swing_z * z
            swing *= np.deg2rad(SWING_DEG) / max(np.deg2rad(SWING_DEG), np.linalg.norm(swing))
            pose[19 + i] = rv(mat(swing) @ mat(twist * axis) @ self.base_local[19 + i])
        return pose, joints

    def encode_staged(self, pose):
        wrist = []
        for i in self.sides:
            delta = mat(pose[19 + i]) @ self.base_local[19 + i].T
            twist, swing = balance.split_rotation(delta, self.axes[i])
            wrist.extend((twist, *(swing @ self.bases[18 + i][:, 1:])))
        return np.r_[self.encode(pose), wrist]

    def pole(self, pose):
        _, world = prior.fk(pose, self.pack, self.rest, self.parents)
        return [rv(world[20 + i] @ self.targets[i].T) for i in self.sides]

    def residual(self, x):
        pose, _ = self.apply(x)
        rotation = np.concatenate(self.pole(pose))
        elbow_swing = [np.linalg.norm(x[3 * balance.JOINTS.index(18 + i) + 1:
                                        3 * balance.JOINTS.index(18 + i) + 3])
                       for i in self.sides]
        wrist_swing = np.linalg.norm(x[BODY_COUNT:].reshape(-1, 3)[:, 1:], axis=1)
        body = x[:BODY_COUNT]
        regularizers = np.r_[(whole.EXTRA_WEIGHT[:, None] * body[whole.UPPER_COUNT:-6].reshape(-1, 3)).ravel(),
                              24. * body[-6:-3], 65. * body[-3:]]
        return np.r_[self.residual_balance(x, 65.), regularizers,
                     ANGLE_WEIGHT * rotation,
                     36 * np.maximum(np.asarray(elbow_swing) - np.deg2rad(35.), 0.),
                     160 * np.maximum(wrist_swing - np.deg2rad(SWING_DEG), 0.)]

    def bounds(self, stage, rate):
        limit = np.zeros(BODY_COUNT + 3 * len(self.sides))
        for n, joint in enumerate(balance.JOINTS):
            if joint in (18, 19) and stage:
                i = joint - 18
                limit[3*n:3*n+3] = np.deg2rad((rate * self.ramps[i], 50., 50.)) if stage >= 2 else (
                    np.deg2rad(rate * self.ramps[i]) if i in self.sides else 0., 0., 0.)
            elif stage >= 2 and joint in (13, 14):
                limit[3*n:3*n+3] = np.deg2rad(18.)
            elif stage >= 2 and joint in (16, 17):
                limit[3*n:3*n+3] = np.deg2rad((110., 35., 35.))
            elif stage == 3:
                limit[3*n:3*n+3] = np.deg2rad(13.)
        if stage == 3:
            limit[whole.UPPER_COUNT:BODY_COUNT] = np.r_[
                np.deg2rad(np.repeat(whole.EXTRA_CAPS_DEG, 3)), np.full(3, np.deg2rad(whole.ROOT_CAP_DEG)),
                np.full(3, whole.SHIFT_CAP_M)]
        limit[BODY_COUNT:] = np.tile(np.deg2rad((TWIST_DEG, SWING_DEG, SWING_DEG)), len(self.sides))
        return limit

    def solve_stage(self, stage, rate, starts):
        bounds = self.bounds(stage, rate)
        active = bounds > 0
        upper = bounds[active]

        def expand(x):
            vector = np.zeros(len(bounds))
            vector[active] = x
            return vector

        trials = []
        for start in starts:
            trial = least_squares(lambda x: self.residual(expand(x)),
                                  np.clip(start[active], -.999*upper, .999*upper),
                                  bounds=(-upper, upper), max_nfev=105,
                                  ftol=1e-6, xtol=1e-6, gtol=1e-6)
            vector = expand(trial.x)
            if trial.status >= 0 and not any(np.linalg.norm(vector - other) < .03 for _, other in trials):
                trials.append((trial, vector))
        return trials

    def exact_wrist(self, pose):
        exact, _ = balance.Balance.attach_targets(self, pose.copy())
        values = self.angles(exact)
        if any(abs(a['wrist_twist_deg']) > TWIST_DEG or a['wrist_swing_deg'] > SWING_DEG for a in values.values()):
            return None
        return exact


def skinned(layer, fit, pose, template, weights):
    # Partial stages must render their achieved wrists. Smooth around that achieved orientation.
    targets = fit.targets
    _, world = prior.fk(pose, fit.pack, fit.rest, fit.parents)
    fit.targets = {i: world[20 + i] for i in fit.sides}
    try:
        _, mesh, joints, _ = prior.smooth_skin(layer, fit, pose, template, weights)
    finally:
        fit.targets = targets
    assert np.max(np.abs(joints[:22] - prior.fk(pose, fit.pack, fit.rest, fit.parents)[0])) < 2e-6
    return mesh


def compare(item, baseline):
    return (item['landmarks']['rmse_px'] <= baseline['landmarks']['rmse_px'] + BODY_SLACK_PX and
            item['landmarks']['wrist_rmse_px'] <= baseline['landmarks']['wrist_rmse_px'] + WRIST_SLACK_PX and
            all(m['local_intersections'] <= baseline['surface'][side]['local_intersections']
                for side, m in item['surface'].items()))


def angular(item):
    return max(item['landmarks']['wrist_target_error_deg'].values())


def rank(item, baseline):
    increases = sum(max(m['edges'][region]['stretch_p95_pct'] -
                        baseline['surface'][side]['edges'][region]['stretch_p95_pct'], 0.)
                    for side, m in item['surface'].items() for region in ('elbow', 'upper_arm'))
    return whole.rank(item) + .35 * increases + .65 * angular(item)


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cases, fits = gate.inputs()
    previous = read(PREVIOUS / 'evidence/results.json')
    assert fits == previous['body_fits']
    fallback = read(prior.ANGLE / 'evidence/results.json')['cases']
    samples = read(gate.RUN / 'evidence/hands.json')['samples']
    inputs = read(gate.RUN / 'evidence/inputs.json')
    model, Camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    src.OUT, prior.OUT, proj.RUN = gate.OUT, OUT, RUN
    template = layer.v_template.numpy().astype(float)
    rest = (layer.J_regressor @ layer.v_template).numpy().astype(float)
    weights = layer.lbs_weights.numpy().astype(float)
    parents = layer.parents.numpy()
    faces = np.asarray(model.face, np.int32)
    parts = proj.groups(layer, faces)
    labels = np.zeros(len(faces), np.uint8)
    for i, name in enumerate(('head', 'L_hand', 'R_hand'), 1):
        labels[parts == name] = i
    extra_edges = whole.region_edges(faces, parts)
    means = layer.pose_mean.numpy().reshape(-1, 3)[25:]
    neutral = np.zeros((53, 3), np.float32)
    neutral[23:] = -means
    _, rest_hand = src.mesh(layer, neutral, dict(betas=np.zeros(10), global0=np.zeros(3)))
    cameras = gate.cameras()
    assert [sha(p) for p in cameras] == previous['cameras'] == inputs['cameras']
    camera_models = [Camera(p) for p in cameras]
    camera_data = list(map(read, cameras))
    (OUT / 'export').mkdir(exist_ok=True)
    results, grids = {}, {}
    for key, sides in balance.FRAMES.items():
        case = cases[key]
        body, pack, views = case['body'], case['pack'], case['views']
        _, world = prior.fk(body, pack, rest, parents)
        native, receipts = src.attach(body, layer, means, rest_hand, views,
                                      gate.receipts_for_attachment(key, samples[key]), key, world)
        assert tuple(i for i, side in enumerate(src.SIDES) if receipts[side]['source'] != 'D v3') == sides
        _, native_world = prior.fk(native, pack, rest, parents)
        targets = {i: native_world[20 + i] for i in sides}
        fit = StagedFit(case, rest, parents, camera_models, native, targets, sides)
        old_obj = previous['cases'][key]['obj']
        old_path = whole.OUT / 'export' / old_obj['name']
        ref_path = prior.PREVIOUS / fallback[key]['obj']['name']
        assert sha(old_path) == old_obj['sha256'] and sha(ref_path) == fallback[key]['obj']['sha256']
        old_mesh, old_faces = src.load_obj(old_path)
        reference, ref_faces = src.load_obj(ref_path)
        assert np.array_equal(faces, old_faces) and np.array_equal(faces, ref_faces)
        pose_path = whole.OUT / f'{key}_pose.npz'
        with np.load(pose_path) as prior_pose:
            old = prior_pose['joint']
        assert np.max(np.abs(skinned(layer, fit, old, template, weights) - old_mesh)) < 1e-8
        masks = balance.regions(fit, template, weights, faces)
        baseline = whole.evaluate(fit, old, old_mesh, reference, old_mesh, masks, extra_edges)

        def inspect(pose, vector, details):
            joints = prior.fk(pose, pack, rest, parents)[0]
            depth = fit.observations(joints)[1]
            if np.any(depth[:, fit.valid.any(axis=0)] < prior.MIN_DEPTH_M):
                return None
            if not all(a['wrist_swing_deg'] <= SWING_DEG + 1e-6 and abs(a['wrist_twist_deg']) <= TWIST_DEG + 1e-6
                       for a in fit.angles(pose).values()):
                return None
            mesh = skinned(layer, fit, pose, template, weights)
            item = whole.evaluate(fit, pose, mesh, reference, old_mesh, masks, extra_edges)
            item.update(details)
            item.update(eligible=compare(item, baseline), rank=rank(item, baseline))
            return item, pose, mesh, vector

        seeds = [fit.encode_staged(fit.pose), fit.encode_staged(native)]
        stages, stage_records, candidates = {}, {}, []
        for stage, name in enumerate(STAGES):
            pool = []
            for rate in CAPS if stage else (CAPS[0],):
                starts = seeds[:2]
                if stage >= 2:
                    alternate = fit.encode_staged(old)
                    starts = [*starts, alternate]
                for trial, x in fit.solve_stage(stage, rate, starts):
                    pose, _ = fit.apply(x)
                    details = dict(stage=name, max_rate_deg_per_cm=rate, objective=float(2*trial.cost),
                                   nfev=int(trial.nfev), status=int(trial.status))
                    result = inspect(pose, x, dict(details, wrist_projection=False))
                    if result is not None:
                        pool.append(result)
                    if max(np.rad2deg(np.linalg.norm(v)) for v in fit.pole(pose)) < 30.:
                        exact = fit.exact_wrist(pose)
                        if exact is not None:
                            result = inspect(exact, fit.encode_staged(exact), dict(details, wrist_projection=True))
                            if result is not None:
                                pool.append(result)
            assert pool, (key, name)
            feasible = [entry for entry in pool if entry[0]['eligible']]
            matched = [entry for entry in feasible if angular(entry[0]) <= ANGLE_GOAL_DEG]
            stage_choice = min(matched or feasible or pool, key=lambda item: item[0]['rank'])
            closest = min(feasible or pool, key=lambda item: angular(item[0]))
            stages[name] = stage_choice
            stage_records[name] = dict(selected=stage_choice[0], closest=closest[0], evaluated=len(pool),
                                       eligible=len(feasible), within_orientation_goal=len(matched))
            candidates.extend(matched)
            seeds = [stage_choice[3], closest[3]]
            info = stage_choice[0]
            print(key, name, 'err', np.round(list(info['landmarks']['wrist_target_error_deg'].values()), 2).tolist(),
                  'closest', round(angular(closest[0]), 2), 'matched', len(matched),
                  'rank', round(info['rank'], 2), '12pt', round(info['landmarks']['rmse_px'], 2),
                  'arm', {s: tuple(round(q['edges'][p]['stretch_p95_pct'], 1) for p in ('twist_ramp', 'elbow'))
                          + (q['local_intersections'],) for s, q in info['surface'].items()}, flush=True)
        continuation = []
        if not candidates:
            # At a hard case, walk from the archived exact solution to a tighter rate
            # and verify intermediate meshes before accepting a pose.
            archive_seed = fit.encode_staged(old)
            for rate in CONTINUATION_CAPS:
                limits = fit.bounds(3, rate)
                clipped = np.clip(archive_seed, -limits, limits)
                trials = fit.solve_stage(3, rate, [clipped, stages['full body'][3]])
                vectors = [(clipped, 0.)]
                for _, fitted in trials:
                    vectors.extend(((1. - fraction) * clipped + fraction * fitted, fraction)
                                   for fraction in (.25, .5, 1.))
                for vector, fraction in vectors:
                    pose, _ = fit.apply(vector)
                    exact = fit.exact_wrist(pose)
                    result = inspect(exact if exact is not None else pose, vector,
                                     dict(stage='full body continuation', max_rate_deg_per_cm=rate,
                                          fraction=fraction, wrist_projection=exact is not None))
                    if result is None:
                        continue
                    continuation.append(result)
                    if result[0]['eligible'] and angular(result[0]) <= ANGLE_GOAL_DEG:
                        candidates.append(result)
        if candidates:
            # Rank candidates close to the target with a penalty for shifting strain to the elbow/upper arm.
            selected, pose, mesh, _ = min(candidates, key=lambda item: item[0]['rank'])
        else:
            selected, pose, mesh = dict(baseline, stage='previous fit retained', eligible=True,
                                        wrist_projection=True, rank=rank(baseline, baseline)), old, old_mesh
        assert selected['eligible']
        assert np.array_equal(pose[23:], old[23:])
        assert all(np.array_equal(pose[19 + i], body[19 + i]) for i in set(range(2)) - targets.keys())
        selected['relative_to_previous'] = fit.change(pose, old)
        base_hits = skin.self_intersections(old_mesh, faces)
        selected_hits = skin.self_intersections(mesh, faces)
        baseline['whole_body_intersections'] = len(base_hits)
        selected['whole_body_intersections'] = len(selected_hits)
        variants = {'previous': old_mesh}
        if not candidates:
            variants['staged attempt'] = stages['full body'][2]
        variants['joint fit'] = mesh
        export = prior.export(key, variants, faces, world[0],
                              labels, views, inputs['cases'][key]['images'], camera_data, grids)
        np.savez_compressed(OUT / f'{key}_pose.npz', **pack, joint=pose,
                            **{name.replace(' ', '_'): entry[1] for name, entry in stages.items()})
        results[key] = dict(previous=baseline, selected=selected, stages=stage_records,
                            continuation=[entry[0] for entry in continuation],
                            sources=receipts, input_pose_sha256=sha(pose_path), input_obj_sha256=sha(old_path), **export)
        print(key, 'chosen', selected['stage'], 'exact', selected['wrist_projection'],
              'angular', np.round(list(selected['landmarks']['wrist_target_error_deg'].values()), 3).tolist(),
              'rank', round(selected['rank'], 3), flush=True)
    archive = OUT / 'video004_07_09_wilor_staged_OBJ.zip'
    with ZipFile(archive, 'x', ZIP_DEFLATED) as z:
        for item in results.values():
            name = item['obj']['name']
            z.write(OUT / 'export' / name, name)
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist()) == len(results)
        assert all(sha256(z.read(r['obj']['name'])).hexdigest() == r['obj']['sha256'] for r in results.values())
    write(RUN / 'evidence/results.json', dict(cases=results, cameras=inputs['cameras'], body_fits=fits,
          stage_order=STAGES, forearm_caps_deg_cm=CAPS, continuation_caps_deg_cm=CONTINUATION_CAPS,
          wrist_twist_cap_deg=TWIST_DEG,
          wrist_swing_cap_deg=SWING_DEG, orientation_goal_deg=ANGLE_GOAL_DEG, body_slack_px=BODY_SLACK_PX,
          wrist_slack_px=WRIST_SLACK_PX, angle_weight=ANGLE_WEIGHT,
          archive=dict(name=archive.name, sha256=sha(archive)), exit_status=0))


if __name__ == '__main__':
    main()
