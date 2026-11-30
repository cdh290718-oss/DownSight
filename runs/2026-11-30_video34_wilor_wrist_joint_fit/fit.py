"""Refine archived D v3 solutions with exact camera-frame WiLoR wrist targets."""
from hashlib import sha256
import importlib.util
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
OUT = ROOT / 'outputs/video34_wilor_wrist_joint_fit_20261130'
ANGLE = RUN.parent / '2026-11-30_video34_wilor_wrist_angle_gate'
PREVIOUS = ROOT / 'outputs/video34_wilor_wrist_angle_gate_20261130/export'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, RUN.parent / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


skin = load('wrist_skin', '2026-11-29_video004_local_wrist_skinning/audit.py')
proj = load('mesh_project', '2026-11-30_video34_wrist_angle_projection/project.py')
audit, gate, src = skin.old, proj.gate, proj.src
read, sha, write = gate.read, gate.sha, gate.write
mat, rv = src.mat, src.rv
SPINE = (3, 6, 9)
HUBER = 2.5 * 8 * np.sqrt(2)
REGULARIZER = dict(forearm_twist=3., forearm_swing=16., wrist_twist=18.,
                   wrist_swing=8., spine=15., collar=14., upper_arm=12.)
HEAD_SCALE_M = .015
MIN_DEPTH_M = .0001


def angle(rotation):
    return float(np.rad2deg(np.linalg.norm(rv(rotation))))


def fk(pose, pack, rest, parents):
    local = mat(pose[:21])
    rotations = [mat(pose[21]) @ mat(pack['global0'])]
    positions = [rest[0] + pose[22]]
    for i, parent in enumerate(parents[1:22], 1):
        positions.append(positions[parent] + rotations[parent] @ (rest[i] - rest[parent]))
        rotations.append(rotations[parent] @ local[i - 1])
    return np.array(positions), np.array(rotations)


class Fit:
    def __init__(self, case, rest, parents, cameras, detected_pose, targets, sides):
        self.base = case['body'].astype(float)
        self.pose = detected_pose.astype(float)
        self.pack = case['pack']
        self.rest = rest
        self.parents = parents
        self.cameras = cameras
        self.transforms = case['views']
        self.targets = targets
        self.sides = sides
        self.points = case['row']['points']
        self.indices = [p['native_index'] for p in self.points]
        self.xy = np.asarray([p['xy'] for p in self.points]).transpose(1, 0, 2)
        self.valid = np.asarray([p['valid'] for p in self.points]).T
        self.head = np.asarray(case['row']['head_position'])
        self.groups = {group: np.array([p['group'] == group for p in self.points])
                       for group in ('body', 'shoulder', 'wrist')}
        self.axes = [audit.unit(rest[20 + i] - rest[18 + i]) for i in range(2)]
        self.base_local = mat(self.base[:21])
        self.pose[[19 + i for i in sides]] = self.base[[19 + i for i in sides]]

    def state(self, x, active, axial_only, targets):
        pose = self.pose.copy()
        increments = x.reshape(-1, 1) * np.array([self.axes[i] for i in self.sides]) if axial_only else x.reshape(-1, 3)
        pose[np.array(active) - 1] = rv(self.base_local[np.array(active) - 1] @ mat(increments))
        joints, world = fk(pose, self.pack, self.rest, self.parents)
        for side, target in targets.items():
            wrist = 20 + side
            pose[wrist - 1] = rv(world[18 + side].T @ target)
        return pose, joints, world

    def observations(self, joints):
        selected = joints[self.indices]
        viewed = np.array([selected @ t[:3, :3].T + t[:3, 3] for t in self.transforms])
        uv = np.array([camera.world2camera(x) for camera, x in zip(self.cameras, viewed)])
        return uv, viewed[..., 2]

    def residual(self, x, active, axial_only, targets, wrist_prior):
        pose, joints, _ = self.state(x, active, axial_only, targets)
        uv, depth = self.observations(joints)
        errors = uv - self.xy
        norm = np.linalg.norm(errors, axis=-1)
        large = norm > HUBER
        # Preserve the radial 2D Huber cost before averaging over the valid views per point.
        errors[large] *= (np.sqrt(HUBER * (2 * norm[large] - HUBER)) / norm[large])[:, None]
        residuals = []
        for group, mask in self.groups.items():
            valid = self.valid[:, mask]
            counts = valid.sum(axis=0).clip(min=1)
            weights = np.sqrt((.25 if group == 'shoulder' else 1.) /
                              (counts * max(int(valid.any(axis=0).sum()), 1)))
            residuals.append((errors[:, mask] * weights[None, :, None])[valid].ravel())
        residuals += [8 * (joints[15] - self.head) / HEAD_SCALE_M,
                      8000 * np.maximum(MIN_DEPTH_M - depth[:, self.valid.any(axis=0)], 0).ravel()]
        for joint in active:
            delta = rv(self.base_local[joint - 1].T @ mat(pose[joint - 1]))
            if joint in (18, 19):
                axis = self.axes[joint - 18]
                twist = np.dot(delta, axis) * axis
                residuals += [REGULARIZER['forearm_twist'] * twist,
                              REGULARIZER['forearm_swing'] * (delta - twist)]
            else:
                group = 'spine' if joint in SPINE else ('collar' if joint in (13, 14) else 'upper_arm')
                residuals.append(REGULARIZER[group] * delta)
        if wrist_prior:
            for side in self.sides:
                wrist = 20 + side
                delta = rv(mat(pose[wrist - 1]) @ self.base_local[wrist - 1].T)
                axis = self.axes[side]
                twist = np.dot(delta, axis) * axis
                residuals += [REGULARIZER['wrist_twist'] * twist,
                              REGULARIZER['wrist_swing'] * (delta - twist)]
        return np.concatenate(residuals)

    def solve(self, mode, local=None):
        axial_only = mode == 'forearm'
        constrained = mode != 'position control'
        active = [18 + side for side in self.sides]
        if not axial_only:
            active = [*SPINE, 13, 14, 16, 17, 18, 19]
        starts = [np.zeros(len(active) * (1 if axial_only else 3))]
        if axial_only:
            # Both sides of the half-turn are plausible at initialization.
            starts.extend(np.deg2rad(100 * np.array(signs))
                          for signs in product((-1, 1), repeat=len(active)))
        elif constrained:
            starts.append(np.concatenate([rv(self.base_local[j - 1].T @ mat(local[j - 1])) for j in active]))
        else:
            # The position control holds the same finger pose and uses the D v3 wrist on the test sides.
            targets = {i: r for i, r in self.targets.items() if i not in self.sides}
        if constrained:
            targets = self.targets
        limit = np.deg2rad(185 if axial_only else 175)
        fit = min((least_squares(self.residual, x, bounds=(-limit, limit),
                   args=(active, axial_only, targets, constrained), max_nfev=200,
                   ftol=1e-8, gtol=1e-8, xtol=1e-8) for x in starts), key=lambda v: v.cost)
        pose, joints, _ = self.state(fit.x, active, axial_only, targets)
        _, depth = self.observations(joints)
        assert (depth[:, self.valid.any(axis=0)] >= MIN_DEPTH_M).all()
        assert fit.success, fit.message
        return pose, dict(objective=float(2 * fit.cost), evaluations=int(fit.nfev), status=int(fit.status))

    def measure(self, pose):
        joints, world = fk(pose, self.pack, self.rest, self.parents)
        uv, _ = self.observations(joints)
        err = np.linalg.norm(uv - self.xy, axis=-1)
        base, _ = fk(self.base, self.pack, self.rest, self.parents)
        return dict(rmse_px=float(np.sqrt(np.mean(err[self.valid] ** 2))),
                    wrist_rmse_px=float(np.sqrt(np.mean(err[:, self.groups['wrist']][self.valid[:, self.groups['wrist']]] ** 2))),
                    wrist_shift_mm=(1000 * np.linalg.norm(joints[20:22] - base[20:22], axis=1)).tolist(),
                    head_residual_mm=float(1000 * np.linalg.norm(joints[15] - self.head)),
                    spine_delta_deg=[angle(mat(pose[j - 1]) @ self.base_local[j - 1].T) for j in SPINE],
                    wrist_target_error_deg={src.SIDES[i]: angle(world[20 + i] @ r.T) for i, r in self.targets.items()},
                    wrist_local_delta_deg={src.SIDES[i]: angle(mat(pose[19 + i]) @ self.base_local[19 + i].T) for i in self.sides},
                    observations=int(self.valid.sum()), per_eye_projection_px=uv.tolist())


def smooth_skin(layer, fit, pose, template, weights):
    # Separate the new axial elbow rotation so it can ramp up along the forearm.
    unrolled = pose.copy()
    for i in fit.sides:
        e = 18 + i
        old = fit.base_local[e - 1]
        current = mat(pose[e - 1])
        _, axial, _ = audit.angle_decomposition(np.eye(3), old.T @ current, fit.axes[i])
        unrolled[e - 1] = rv(current @ axial.T)
    j, ref_world = fk(unrolled, fit.pack, fit.rest, fit.parents)
    for i in fit.sides:
        unrolled[19 + i] = rv(ref_world[18 + i].T @ fit.targets[i])
    vertices, ref_joints = src.mesh(layer, unrolled, fit.pack)
    raw, native = src.mesh(layer, pose, fit.pack)
    assert np.max(np.abs(j - native[:22])) < 2e-6
    assert np.max(np.abs(ref_joints[:55] - native[:55])) < 2e-6
    _, ref_t, _ = skin.skin_inputs(layer, unrolled, fit.pack)
    _, transforms, to_camera = skin.skin_inputs(layer, pose, fit.pack)
    original_corrective = unrolled.copy()
    for i in fit.sides:
        original_corrective[19 + i] = fit.base[19 + i]
    rest_posed, _, _ = skin.skin_inputs(layer, original_corrective, fit.pack)
    final = vertices.astype(float)
    support = {}
    for i in fit.sides:
        e, w = 18 + i, 20 + i
        _, weight, roll, _ = skin.weights_at_wrist(template, fit.rest, weights, i)
        active = weight > 0
        assert (weights[active, e] > 0).any()
        twist = rv(transforms[e, :3, :3] @ ref_t[e, :3, :3].T)
        rotation = skin.Rotation.from_rotvec((roll[active, None] - 1.) * twist)
        center = transforms[e, :3, :3] @ fit.rest[w] + transforms[e, :3, 3]
        patched = to_camera(skin.dqs(rest_posed[active], weights[active], transforms, e, (rotation, center)))
        final[active] += weight[active, None] * (patched - vertices[active])
        support[i] = active
    return raw, final, native, support


def export(key, meshes, faces, root, labels, views, input_hashes, cams, grids):
    obj = OUT / 'export' / (key + '_wilor_joint_fit_cam3_m.obj')
    meshes['joint fit'] = skin.save_obj(obj, meshes['joint fit'], faces)
    ortho = mat([0., np.pi/2, 0.])
    bases = (root, root @ ortho)
    coords = [np.vstack(list(meshes.values())) @ basis for basis in bases]
    centers = [(v.min(0) + v.max(0)) * .5 for v in coords]
    scale = min(min(315 / np.ptp(v[:, 0]), 440 / np.ptp(v[:, 1])) for v in coords)
    full = []
    rows = []
    visible = {}
    for mode, vertices in meshes.items():
        scene = proj.make_scene(vertices, faces)
        panes = []
        visible[mode] = {}
        for i, (eye, transform, camera) in enumerate(zip(src.SIDES, views, cams)):
            photo_file = gate.OUT / 'images' / f'{key}_{eye}.png'
            assert sha(photo_file) == input_hashes[i]
            photo = cv2.imread(str(photo_file))
            assert photo.shape == (720, 1280, 3)
            cache_key = (eye, transform.tobytes())
            if cache_key not in grids:
                grids[cache_key] = proj.units_by_eye(transform, camera, photo.shape[1::-1])
            overlay, pixels = proj.mesh_overlay(scene, len(faces), labels, photo, grids[cache_key])
            visible[mode][eye] = pixels
            panes.append(proj.header(overlay, f'{key} cam{i+3}  {mode}',
                                     zip(proj.CATEGORIES, proj.COLORS)))
        rows.append(np.hstack(panes))
        panels = []
        for basis, center, direction in zip(bases, centers, ('front', 'side')):
            tile = src.free_render(vertices, faces, basis, center, scale)
            tile = cv2.copyMakeBorder(tile, 36, 0, 0, 0, cv2.BORDER_CONSTANT, value=src.DARK)
            proj.label(tile, f'{mode}  |  {direction}', (14, 25), .65)
            panels.append(tile)
        full.append(np.hstack(panels))
    return dict(obj=dict(name=obj.name, sha256=sha(obj)),
                mesh_projection=proj.save(key + '_mesh', np.vstack(rows)),
                full_body=proj.save(key + '_obj', np.vstack(full)),
                visible_pixels=visible)


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    probe = 'probe' in sys.argv[1:]
    cases, fits = gate.inputs()
    reference = read(ANGLE / 'evidence/results.json')
    assert fits == reference['body_fits']
    reference = reference['cases']
    original = read(gate.RUN / 'evidence/inputs.json')
    samples = read(gate.RUN / 'evidence/hands.json')['samples']
    model, Camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    src.OUT = gate.OUT
    proj.RUN = RUN
    template = layer.v_template.numpy().astype(float)
    rest = (layer.J_regressor @ layer.v_template).numpy().astype(float)
    parents = layer.parents.numpy()
    weights = layer.lbs_weights.numpy().astype(float)
    faces = np.asarray(model.face, np.int32)
    part_labels = proj.groups(layer, faces)
    labels = np.zeros(len(faces), np.uint8)
    for i, name in enumerate(('head', 'L_hand', 'R_hand'), 1):
        labels[part_labels == name] = i
    means = layer.pose_mean.numpy().reshape(-1, 3)[25:]
    neutral = np.zeros((53, 3), np.float32)
    neutral[23:] = -means
    _, rest_hand = src.mesh(layer, neutral, dict(betas=np.zeros(10), global0=np.zeros(3)))
    cameras = gate.cameras()
    assert [sha(p) for p in cameras] == original['cameras']
    camera_models = [Camera(p) for p in cameras]
    camera_data = list(map(read, cameras))
    (OUT / 'export').mkdir(exist_ok=True)
    results, grids = {}, {}
    for key, case in cases.items():
        ref = reference[key]
        sides = [i for i, s in enumerate(src.SIDES) if ref['hands'][s]['mode'] == 'fingers only']
        if not sides:
            continue
        body, pack, views = case['body'], case['pack'], case['views']
        _, world = fk(body, pack, rest, parents)
        native, receipts = src.attach(body, layer, means, rest_hand, views,
                                      gate.receipts_for_attachment(key, samples[key]), key, world)
        _, native_world = fk(native, pack, rest, parents)
        targets = {i: native_world[20 + i] for i, s in enumerate(src.SIDES)
                   if samples[key][s]['status'] == 'WiLoR'}
        gated = native.copy()
        gated[[19 + i for i in sides]] = body[[19 + i for i in sides]]
        fit = Fit(case, rest, parents, camera_models, native, targets, sides)
        previous_file = PREVIOUS / ref['obj']['name']
        assert sha(previous_file) == ref['obj']['sha256']
        before, topology = src.load_obj(previous_file)
        expected, prior_joints = src.mesh(layer, gated, pack)
        assert np.array_equal(faces, topology) and np.max(np.abs(before - expected)) < 1e-8
        assert np.max(np.abs(fk(gated, pack, rest, parents)[0] - prior_joints[:22])) < 1e-6
        local, local_status = fit.solve('forearm')
        control, control_status = fit.solve('position control')
        joint_pose, joint_status = fit.solve('joint', local)
        poses = {'90 deg fallback': gated, 'forearm only': local, 'joint fit': joint_pose,
                 'position control': control}
        scores = {mode: fit.measure(pose) for mode, pose in poses.items()}
        assert abs(scores['90 deg fallback']['rmse_px'] - ref['rmse_px']) < .001
        assert max(scores['forearm only']['wrist_shift_mm']) < .001
        assert max(scores['joint fit']['wrist_target_error_deg'].values()) < .001
        assert np.array_equal(control[[19 + i for i in sides]], body[[19 + i for i in sides]])
        assert np.array_equal(joint_pose[23:], native[23:])
        for i in set(range(2)) - targets.keys():
            assert np.array_equal(joint_pose[19 + i], body[19 + i])
        rot0 = mat(control[np.array(SPINE) - 1])
        rot1 = mat(joint_pose[np.array(SPINE) - 1])
        out = dict(input_obj_sha256=sha(previous_file), scores=scores, wrists={}, wilor_sources=receipts,
                   fitted_vs_position_control_spine_deg=[angle(a @ b.T) for a, b in zip(rot1, rot0)],
                   optimizer={'forearm only': local_status, 'joint fit': joint_status,
                              'position control': control_status})
        raw, final, measured_joints, support = smooth_skin(layer, fit, joint_pose, template, weights)
        assert np.max(np.abs(measured_joints[:22] - fk(joint_pose, pack, rest, parents)[0])) < 1e-6
        _, local_mesh, _, _ = smooth_skin(layer, fit, local, template, weights)
        for i in sides:
            axis = fit.axes[i]
            wrist = rest[20 + i]
            length = np.linalg.norm(wrist - rest[18 + i]) * 1000
            cuts = {name: audit.section(template, faces, wrist, axis, offset)
                    for name, offset in (('wrist', 0), ('elbow', -length))}
            region = faces[support[i][faces].any(1)]
            variants = {'90 deg fallback': before, 'forearm only': local_mesh,
                        'joint fit LBS': raw, 'joint fit': final}
            out['wrists'][src.SIDES[i]] = dict(
                sections={mode: {name: audit.metrics(audit.contour(mesh, cut))
                                 for name, cut in cuts.items()} for mode, mesh in variants.items()},
                edited_region_intersections={mode: len(skin.self_intersections(mesh, region))
                                             for mode, mesh in variants.items()})
        print(key, [(m, round(q['rmse_px'], 3), np.round(q['spine_delta_deg'], 2).tolist(),
                     {s: round(d, 2) for s, d in q['wrist_target_error_deg'].items()})
                    for m, q in scores.items()], flush=True)
        print({s: ({m: tuple(round(d[k]['equivalent_diameter_mm'], 1) for k in ('wrist', 'elbow'))
                    for m, d in rec['sections'].items()}, rec['edited_region_intersections'])
               for s, rec in out['wrists'].items()}, flush=True)
        if not probe:
            out.update(export(key, {'90 deg fallback': before, 'forearm only': local_mesh, 'joint fit': final},
                              faces, world[0], labels, views, original['cases'][key]['images'],
                              camera_data, grids))
            np.savez_compressed(OUT / f'{key}_pose.npz', joint=joint_pose, forearm=local,
                                position_control=control, **pack)
        results[key] = out
    assert len(results) == 5 and sum(len(r['wrists']) for r in results.values()) == 7
    if probe:
        return
    archive = OUT / 'video34_wilor_joint_fit_OBJ.zip'
    with ZipFile(archive, 'x', ZIP_DEFLATED) as z:
        for record in results.values():
            name = record['obj']['name']
            z.write(OUT / 'export' / name, name)
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist()) == len(results)
        assert all(sha256(z.read(r['obj']['name'])).hexdigest() == r['obj']['sha256']
                   for r in results.values())
    write(RUN / 'evidence/results.json', dict(cases=results, pairs=len(results),
          fitted_hands=sum(len(r['wrists']) for r in results.values()), original_pairs=len(cases),
          summary_rmse_px={mode: float(np.sqrt(np.average([r['scores'][mode]['rmse_px']**2 for r in results.values()],
                           weights=[r['scores'][mode]['observations'] for r in results.values()]))) for mode in poses},
          cameras=original['cameras'], body_fits=fits, head_scale_m=HEAD_SCALE_M, huber_px=HUBER,
          regularizer_px_per_rad=REGULARIZER, archive=dict(name=archive.name, sha256=sha(archive)), exit_status=0))


if __name__ == '__main__':
    main()
