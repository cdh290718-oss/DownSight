"""Fit pelvis, trunk, arms, and legs together using stereo positions and camera-frame wrists."""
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
OUT = ROOT / 'outputs/video004_wilor_fullbody_20261130'
BALANCED = RUN.parent / '2026-11-30_video004_arm_rotation_balance'
spec = spec_from_file_location('previous_rotation_balance', BALANCED / 'balance.py')
balance = module_from_spec(spec)
spec.loader.exec_module(balance)
prior, skin, proj, gate, src = balance.prior, balance.skin, balance.proj, balance.gate, balance.src
mat, rv, read, sha, write = balance.mat, balance.rv, balance.read, balance.sha, balance.write
EXTRA = (1, 2, 4, 5, 7, 8, 10, 11, 12, 15)
UPPER_COUNT = len(balance.JOINTS) * 3
EXTRA_CAPS_DEG = (36, 36, 28, 28, 16, 16, 10, 10, 12, 12)
EXTRA_WEIGHT = np.array([18., 18., 21., 21., 19., 19., 24., 24., 20., 20.])
ROOT_CAP_DEG = 17.
SHIFT_CAP_M = .05
# Alternative arm caps preserve alternatives with different trade-offs in the actual mesh.
CAPS = {'v004_07': ((3.5, 4.), (4.25, 4.25), (5., 5.)),
        'v004_09': ((5.75, 8.5), (6.5, 9.25), (7., 10.))}


class WholeBody(balance.Balance):
    def apply(self, x):
        pose, _ = super().apply(x[:UPPER_COUNT])
        others = x[UPPER_COUNT:-6].reshape(-1, 3)
        ids = np.array(EXTRA) - 1
        pose[ids] = rv(self.base_local[ids] @ mat(others))
        pose[21] = rv(mat(x[-6:-3]) @ mat(self.base[21]))
        pose[22] = self.base[22] + x[-3:]
        return self.attach_targets(pose)

    def encode(self, pose):
        ids = np.array(EXTRA) - 1
        return np.r_[self.inverse(pose), rv(np.swapaxes(self.base_local[ids], -1, -2) @ mat(pose[ids])).ravel(),
                     rv(mat(pose[21]) @ mat(self.base[21]).T), pose[22] - self.base[22]]

    def objective(self, x, pelvis_weight):
        residual = self.residual_balance(x, 65.)
        return np.r_[residual, (EXTRA_WEIGHT[:, None] * x[UPPER_COUNT:-6].reshape(-1, 3)).ravel(),
                     pelvis_weight * x[-6:-3], 65. * x[-3:]]

    def solve(self, initial, cap, pelvis_weight, free_extra=True):
        upper = []
        for joint in balance.JOINTS:
            if joint in (18, 19):
                upper.extend((cap[joint - 18] * self.ramps[joint - 18], 100., 100.))
            elif joint in (16, 17):
                upper.extend((120., 36., 36.))
            else:
                upper.extend([13. if joint in prior.SPINE else 20.] * 3)
        limit = np.r_[np.deg2rad([*upper, *np.repeat(EXTRA_CAPS_DEG, 3), *([ROOT_CAP_DEG] * 3)]),
                      np.full(3, SHIFT_CAP_M)]
        if not free_extra:
            limit[UPPER_COUNT:] = 1e-12
        start = np.clip(initial, -.999 * limit, .999 * limit)
        return least_squares(self.objective, start, args=(pelvis_weight,), bounds=(-limit, limit),
                             max_nfev=110, ftol=8e-7, xtol=8e-7, gtol=8e-7,
                             x_scale=np.r_[np.ones(len(limit)-3), np.full(3, .05)])

    def change(self, pose, baseline):
        a = [mat(baseline[21]), *mat(baseline[:21])]
        b = [mat(pose[21]), *mat(pose[:21])]
        joints0, world0 = prior.fk(baseline, self.pack, self.rest, self.parents)
        joints1, world1 = prior.fk(pose, self.pack, self.rest, self.parents)
        return dict(rotations={name: dict(local_deg=prior.angle(r @ q.T), camera_deg=prior.angle(w @ v.T),
                                        position_shift_mm=float(1000 * np.linalg.norm(j - k)))
                              for name, q, r, v, w, k, j in
                              zip(src.JOINT_NAMES[:22], a, b, world0, world1, joints0, joints1)},
                    root_translation_mm=(1000 * (pose[22] - baseline[22])).tolist())


def region_edges(faces, parts):
    shoulder = np.isin(parts, ('L_upperarm', 'R_upperarm'))
    return {name: balance.geometry_edges(faces[mask]) for name, mask in (
            ('upper_arms', shoulder),
            ('trunk', parts == 'trunk'),
            ('legs', np.isin(parts, ('L_thigh', 'R_thigh', 'L_shin', 'R_shin', 'L_foot', 'R_foot'))))}


def evaluate(fit, pose, mesh, arm_reference, prev_mesh, masks, extra_edges):
    out = balance.evaluate(fit, mesh, pose, arm_reference, masks)
    out['extra_surface'] = {name: balance.edge_stats(edges, prev_mesh, mesh) for name, edges in extra_edges.items()}
    return out


def rank(item):
    extra = sum(r['mean_excess_over_15_pct_squared'] for r in item['extra_surface'].values())
    return balance.selection_score(item) + .10 * extra


def blend(fit, old, new, fraction):
    ids = np.array(sorted((*EXTRA, *balance.JOINTS))) - 1
    a, b = mat(old[ids]), mat(new[ids])
    result = old.copy()
    result[ids] = rv(a @ mat(fraction * rv(np.swapaxes(a, -2, -1) @ b)))
    result[21] = rv(mat(old[21]) @ mat(fraction * rv(mat(old[21]).T @ mat(new[21]))))
    result[22] += fraction * (new[22] - old[22])
    return fit.attach_targets(result)[0]


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cases, fits = gate.inputs()
    previous = read(BALANCED / 'evidence/results.json')
    assert fits == previous['body_fits']
    fallback = read(prior.ANGLE / 'evidence/results.json')['cases']
    samples = read(gate.RUN / 'evidence/hands.json')['samples']
    images = read(gate.RUN / 'evidence/inputs.json')['cases']
    model, Camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    src.OUT = gate.OUT
    proj.RUN = RUN
    prior.OUT = OUT
    template = layer.v_template.numpy().astype(float)
    rest = (layer.J_regressor @ layer.v_template).numpy().astype(float)
    parents = layer.parents.numpy()
    weights = layer.lbs_weights.numpy().astype(float)
    faces = np.asarray(model.face, np.int32)
    parts = proj.groups(layer, faces)
    labels = np.zeros(len(faces), np.uint8)
    for i, name in enumerate(('head', 'L_hand', 'R_hand'), 1):
        labels[parts == name] = i
    extra_edges = region_edges(faces, parts)
    means = layer.pose_mean.numpy().reshape(-1, 3)[25:]
    neutral = np.zeros((53, 3), np.float32)
    neutral[23:] = -means
    _, rest_hand = src.mesh(layer, neutral, dict(betas=np.zeros(10), global0=np.zeros(3)))
    cameras = gate.cameras()
    assert [sha(p) for p in cameras] == previous['cameras']
    camera_data = list(map(read, cameras))
    (OUT / 'export').mkdir(exist_ok=True)
    results, grids = {}, {}
    for key, sides in balance.FRAMES.items():
        case = cases[key]
        body, pack, views = case['body'], case['pack'], case['views']
        _, world = prior.fk(body, pack, rest, parents)
        native, receipts = src.attach(body, layer, means, rest_hand, views,
                                      gate.receipts_for_attachment(key, samples[key]), key, world)
        _, native_world = prior.fk(native, pack, rest, parents)
        targets = {i: native_world[20 + i] for i in sides}
        assert tuple(i for i, name in enumerate(src.SIDES) if receipts[name]['source'] != 'D v3') == sides
        fit = WholeBody(case, rest, parents, [Camera(p) for p in cameras], native, targets, sides)
        ref_path = prior.PREVIOUS / fallback[key]['obj']['name']
        old_path = balance.OUT / 'export' / previous['cases'][key]['obj']['name']
        assert sha(ref_path) == fallback[key]['obj']['sha256']
        assert sha(old_path) == previous['cases'][key]['obj']['sha256']
        ref, f0 = src.load_obj(ref_path)
        old_mesh, f1 = src.load_obj(old_path)
        assert np.array_equal(f0, faces) and np.array_equal(f1, faces)
        input_pose = balance.OUT / f'{key}_pose.npz'
        with np.load(input_pose) as saved:
            old = saved['joint']
        _, recreated, _, _ = prior.smooth_skin(layer, fit, old, template, weights)
        assert np.max(np.abs(recreated - old_mesh)) < 1e-8
        masks = balance.regions(fit, template, weights, faces)

        def candidate(pose, details):
            _, mesh, joints, _ = prior.smooth_skin(layer, fit, pose, template, weights)
            assert np.max(np.abs(joints[:22] - prior.fk(pose, pack, rest, parents)[0])) < 2e-6
            q = evaluate(fit, pose, mesh, ref, old_mesh, masks, extra_edges)
            q.update(details)
            q['rank'] = rank(q)
            print(key, details, 'rank', round(q['rank'], 2),
                  'body', round(q['landmarks']['rmse_px'], 2),
                  {side: (round(m['edges']['twist_ramp']['stretch_p95_pct'], 1),
                          round(m['edges']['elbow']['stretch_p95_pct'], 1), m['local_intersections'])
                   for side, m in q['surface'].items()}, flush=True)
            return q, pose, mesh

        baseline = evaluate(fit, old, old_mesh, ref, old_mesh, masks, extra_edges)
        baseline['rank'] = rank(baseline)
        print(key, 'baseline', baseline['rank'], flush=True)
        starts = fit.encode(old)
        pool, controls = [], []
        for cap in CAPS[key]:
            for pelvis_weight in (12., 25.):
                trial = fit.solve(starts, cap, pelvis_weight)
                pose, j = fit.apply(trial.x)
                assert np.min(fit.observations(j)[1][:, fit.valid.any(axis=0)]) >= prior.MIN_DEPTH_M
                pool.append(candidate(pose, dict(cap_deg_per_cm=cap, pelvis_weight=pelvis_weight,
                                                nfev=int(trial.nfev), status=int(trial.status))))
            control = fit.solve(starts, cap, 25., free_extra=False)
            pose, _ = fit.apply(control.x)
            controls.append(candidate(pose, dict(cap_deg_per_cm=cap, nfev=int(control.nfev),
                                                  status=int(control.status), experiment='upper body control')))
        for item, pose, _ in sorted(pool, key=lambda q: q[0]['rank'])[:3]:
            for fraction in (.25, .5, .75):
                pool.append(candidate(blend(fit, old, pose, fraction),
                                      dict(cap_deg_per_cm=item['cap_deg_per_cm'], pelvis_weight=item['pelvis_weight'],
                                           fraction=fraction)))
        # Keep a measured trade-off between mesh shape and the position observations.
        eligible = [entry for entry in pool if
                    all(abs(entry[0]['angles'][side]['wrist_twist_deg']) <= 42.
                        for side in baseline['angles']) and
                    entry[0]['landmarks']['rmse_px'] <= baseline['landmarks']['rmse_px'] + 1. and
                    entry[0]['landmarks']['wrist_rmse_px'] <= baseline['landmarks']['wrist_rmse_px'] + 1.5]
        assert eligible
        no_added_intersections = [entry for entry in eligible if all(
            entry[0]['surface'][side]['local_intersections'] <= baseline['surface'][side]['local_intersections']
            for side in baseline['surface'])]
        selected, pose, mesh = min(no_added_intersections or eligible, key=lambda item: item[0]['rank'])
        assert max(selected['landmarks']['wrist_target_error_deg'].values()) < .001
        assert np.array_equal(pose[23:], old[23:])
        assert all(np.array_equal(pose[19 + i], body[19 + i]) for i in set(range(2)) - targets.keys())
        selected['relative_to_previous'] = fit.change(pose, old)
        upper_item, upper_pose, _ = min(controls, key=lambda item: item[0]['rank'])
        selected['relative_to_upper_control'] = fit.change(pose, upper_pose)
        paired = fit.solve(starts, selected['cap_deg_per_cm'], selected['pelvis_weight'], free_extra=False)
        paired_pose, _ = fit.apply(paired.x)
        if 'fraction' in selected:
            paired_pose = blend(fit, old, paired_pose, selected['fraction'])
        matched, _, _ = candidate(paired_pose,
            dict(experiment='matched upper body control', nfev=int(paired.nfev), status=int(paired.status)))
        # Position-only control uses identical whole-body observations with the observed wrists released.
        fit.targets = {}
        fit.sides = ()
        positional = fit.solve(starts, selected['cap_deg_per_cm'], selected['pelvis_weight'])
        position_pose, _ = fit.apply(positional.x)
        if 'fraction' in selected:
            position_pose = blend(fit, old, position_pose, selected['fraction'])
            position_pose[[19 + i for i in sides]] = body[[19 + i for i in sides]]
        fit.targets, fit.sides = targets, sides
        selected['relative_to_position_control'] = fit.change(pose, position_pose)
        for result, vertices in [(baseline, old_mesh), (selected, mesh)]:
            intersections = skin.self_intersections(vertices, faces)
            counts = {}
            for a, b in intersections:
                pair = ' / '.join(sorted((parts[a], parts[b])))
                counts[pair] = counts.get(pair, 0) + 1
            result['whole_body_intersections'] = dict(total=len(intersections), pairs=counts)
        export = prior.export(key, {'previous': old_mesh, 'joint fit': mesh}, faces, world[0],
                              labels, views, images[key]['images'], camera_data, grids)
        np.savez_compressed(OUT / f'{key}_pose.npz', **pack, joint=pose, upper=upper_pose,
                            matched_upper=paired_pose, position=position_pose)
        results[key] = dict(previous=baseline, selected=selected, upper_control=upper_item,
                            matched_upper_control=matched,
                            wrist_sources=receipts, input_pose_sha256=sha(input_pose), input_obj_sha256=sha(old_path),
                            position_control=dict(status=int(positional.status), nfev=int(positional.nfev),
                                                  landmarks=fit.measure(position_pose)),
                            candidates=[q[0] for q in pool], upper_candidates=[q[0] for q in controls], **export)
    archive = OUT / 'video004_07_09_wilor_fullbody_OBJ.zip'
    with ZipFile(archive, 'x', ZIP_DEFLATED) as z:
        for item in results.values():
            name = item['obj']['name']
            z.write(OUT / 'export' / name, name)
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist()) == len(results)
        assert all(sha256(z.read(r['obj']['name'])).hexdigest() == r['obj']['sha256'] for r in results.values())
    write(RUN / 'evidence/results.json', dict(cases=results, cameras=previous['cameras'], body_fits=fits,
          caps=CAPS, extra_joint_ids=EXTRA, extra_caps_deg=EXTRA_CAPS_DEG, root_cap_deg=ROOT_CAP_DEG,
          translation_cap_m=SHIFT_CAP_M, archive=dict(name=archive.name, sha256=sha(archive)), exit_status=0))


if __name__ == '__main__':
    main()
