"""Carry the EgoSMPLX shape through DV10h arm restarts, WiLoR and shoulder selection."""
import argparse
from copy import copy
import importlib.util
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from egosmplx_pipeline.io import read, sha, write

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OLD = RUN.parent
NETWORK_RUN = OLD / '2026-12-04_dv3_egosmplx_init'
FAST = ROOT / 'runss/2026-12-02_golden_d_v9h'
FOREARM = ROOT / 'runss/2026-12-02_arm_fold_tolerance/selector.py'
SIDES = ('left', 'right')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def arm_modules():
    os.environ['DOWNSIGHT_ARM_CLIP'] = '004'
    sys.path[:0] = [str(OLD / '2026-12-01_video34_early_arm_gallery'), str(FAST)]
    import early_init as early
    return early


def body_cases(output, shard):
    path = output / 'manifests' / f'{shard}.json'
    manifest = read(path)
    cameras = [(path.parent / camera).resolve() for camera in manifest['cameras']]
    cases = {}
    folder = output / 'dv3' / str(shard)
    receipts = []
    for current in (folder, output / 'retry/dv3' / str(shard)):
        if not current.is_dir():
            continue
        selection = read(current / 'selection.json')
        selected = current / 'selected.npz'
        assert read(current / 'fit_complete.json')['steps'] == 20000
        init = read(current / 'initialization.json')
        fit_rows = read(current / 'prepared.json')['items']
        lookup = {row['pair']: (i, row) for i, row in enumerate(fit_rows)}
        if not selection['selected_sha256']:
            continue
        assert sha(selected) == selection['selected_sha256']
        receipts.append(dict(poses_sha256=sha(selected), prepared_sha256=sha(current / 'prepared.json')))
        with np.load(selected, allow_pickle=False) as params:
            for result in selection['rows']:
                if result['status'] != 'ok':
                    continue
                key, index = result['pair'], result['index']
                assert key not in cases
                i, row = lookup[key]
                pose = np.vstack([params[k][index].reshape(-1, 3) for k in ('body_pose', 'delta', 'translation')]
                                 + [np.zeros((30, 3), np.float32)])
                pack = {name: params[name][index] for name in ('global0', 'betas')}
                assert np.array_equal(pack['betas'], np.asarray(row['ego_betas'], np.float32))
                views = [np.asarray(row['inputs']['views'][eye]['camera']['left_to_view']) for eye in SIDES]
                cases[key] = dict(row=row, body=pose, pack=pack, views=views, body_result=result,
                                  initial_bodyvar=init['initial_parameters'][0][i],
                                  initial_translation=init['initial_parameters'][2][i])
    keys = [entry['dv3']['pair'] for entry in manifest['items']]
    if len(keys) != len(cases) or set(cases) != set(keys):
        raise ValueError(f'{shard}: need a feasible fitted body for every pair')
    for entry, key in zip(manifest['items'], keys):
        case = cases[key]
        case['image_paths'] = [(path.parent / image).resolve() for image in entry['images']]
        assert {k: v for k, v in case['row'].items() if k not in ('ego_betas', 'ego_body_pose')} == entry['dv3']
        prediction_file = path.parent / entry['prediction']['file']
        assert sha(prediction_file) == entry['prediction']['sha256']
        with np.load(prediction_file, allow_pickle=False) as predicted:
            assert np.array_equal(predicted['betas'].reshape(10), case['pack']['betas'])
    return {key: cases[key] for key in keys}, cameras, read(folder / 'protocol.json'), receipts


def early_restarts(output, shard):
    fit = runpy.run_path(str(NETWORK_RUN / 'fit.py'))
    early = arm_modules()
    cases, cameras, cfg, receipts = body_cases(output, shard)
    model, camera = early.src.v3.ref.common.setup_model()
    fit['v7'].prev.base.fit.camera_files = lambda: cameras
    groups = [(mode, seed) for mode in early.MODES for seed in early.SEEDS]
    rows = [case['row'] for case in cases.values()]
    problem = fit['NetworkInitialization'](rows * len(groups), cfg, model, camera)
    count = len(rows)
    repeat = len(groups)
    with torch.no_grad():
        problem.bodyvar.copy_(problem.t([case['initial_bodyvar'] for case in cases.values()] * repeat))
        problem.tr.copy_(problem.t([case['initial_translation'] for case in cases.values()] * repeat))
        rest = (problem.fk.rest + torch.einsum('bk,jck->bjc', problem.fixed_betas[:count], problem.fk.shape)).numpy()
        hinges = [early.Hinge(r.astype(float), row['points'], problem.cameras, t.numpy())
                  for r, row, t in zip(rest, rows, problem.transforms)]
        normal = torch.stack([h.normal.float() for h in hinges]).repeat(repeat, 1, 1)
        confidence = torch.stack([h.confidence.float() for h in hinges]).repeat(repeat, 1)
        basis = torch.stack([h.basis.float() for h in hinges]).repeat(repeat, 1, 1, 1)
        signs = torch.stack([h.sign.float() for h in hinges]).repeat(repeat, 1, 1)
        axes = basis[..., 2] * signs[..., :1]
        ids = problem.body_ids.tolist()
        for group, (_, seed) in enumerate(groups):
            where = slice(group*count, (group+1)*count)
            for shoulder, elbow, angle in zip((16, 17), (18, 19), seed):
                if not angle:
                    continue
                axis = rest[:, elbow] - rest[:, shoulder]
                twist = Rotation.from_rotvec(np.deg2rad(angle) * axis / np.linalg.norm(axis, axis=1)[:, None])
                parent, child = ids.index(shoulder-1), ids.index(elbow-1)
                bank = problem.bodyvar[where]
                bank[:, parent] = problem.t((Rotation.from_rotvec(bank[:, parent].numpy()) * twist).as_rotvec())
                bank[:, child] = problem.t((twist.inv() * Rotation.from_rotvec(bank[:, child].numpy())).as_rotvec())
    enabled = problem.t([float(mode == 'hinge') for mode, _ in groups]).repeat_interleave(count)
    optimizer = torch.optim.Adam([{'params': [param]} for param in (problem.bodyvar, problem.delta, problem.tr)])
    checkpoints = {}
    for step in range(early.STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        values = problem.forward()
        objective, valid, _ = problem.objective(values)
        body = problem.parameters()[0]
        local = early.rotation(body)
        torso = early.rotation(problem.delta) @ early.rotation(problem.global0) @ local[:, 2] @ local[:, 5] @ local[:, 8]
        upper = torso[:, None] @ local[:, [12, 13]] @ local[:, [15, 16]]
        hinge_axis = (upper @ axes[..., None]).squeeze(-1)
        cosine = (hinge_axis * normal).sum(-1).clamp(-1, 1)
        elbow = basis.transpose(-1, -2) @ local[:, [17, 18]] @ basis
        flexion = torch.atan2(elbow[:, :, 1, 0], elbow[:, :, 0, 0])
        side_bend = torch.atan2(-elbow[:, :, 2, 0], torch.linalg.vector_norm(elbow[:, :, :2, 0], dim=-1))
        limits = (-flexion-np.deg2rad(15)).relu().square() + (side_bend.abs()-np.deg2rad(20)).relu().square()
        prior = (confidence*(1-cosine) + limits).sum(-1)
        loss = objective + .018*enabled*prior
        assert torch.isfinite(loss).all()
        if step in early.CHECKPOINTS:
            checkpoints['valid_' + str(step)] = valid.detach().numpy().copy()
            checkpoints[str(step)] = torch.cat((body, problem.delta[:, None], problem.tr[:, None]), 1).detach().numpy()
        if step == early.STEPS:
            break
        loss.sum().backward()
        for group, lr in zip(optimizer.param_groups, (.016, .009, .0025)):
            group['lr'] = lr*(1 if step < 800 else .35 if step < 1450 else .12)
        optimizer.step()
        with torch.no_grad():
            problem.bodyvar.mul_((problem.caps[None] / problem.bodyvar.norm(dim=-1).clamp_min(1e-8)).clamp_max(1)[..., None])
    destination = output / 'arms' / str(shard)
    destination.mkdir(parents=True)
    with (destination / 'checkpoints.npz').open('xb') as handle:
        np.savez(handle, **checkpoints)
    write(destination / 'fit.json', dict(shard=shard, pairs=list(cases), sources=receipts,
          steps=early.STEPS, checkpoints=early.CHECKPOINTS, groups=groups,
          parameters_sha256=sha(destination / 'checkpoints.npz'), exit_status=0))


def wrist_seeds(output):
    early = arm_modules()
    model, _ = early.src.v3.ref.common.setup_model()
    photos, cases, receipts = {}, {}, []
    cameras = None
    for path in sorted((output / 'manifests').glob('*.json')):
        shard_cases, paths, _, fit = body_cases(output, path.stem)
        assert not cases.keys() & shard_cases.keys()
        assert cameras is None or cameras == paths
        cameras = paths
        cases.update(shard_cases)
        receipts.extend(fit)
        for key, case in shard_cases.items():
            photos[key] = dict(paths=list(map(str, case['image_paths'])), images=list(map(sha, case['image_paths'])))
    assert cases and cameras
    early.gate.OUT = early.gate.RUN = output
    write(output / 'evidence/inputs.json', dict(cases=photos, cameras=list(map(sha, cameras)),
                                               camera_paths=list(map(str, cameras))))
    early.gate.seed(model.layer['neutral'].eval(), cases, receipts)


def predict_hands(output):
    runner = load('matched_hands', OLD / '2026-11-29_video34_dv3_wrist_gated/predict_hands.py')
    runner.RUN = runner.OUT = output
    inputs = read(output / 'evidence/inputs.json')
    runner.cameras = lambda: list(map(Path, inputs['camera_paths']))
    rect = OLD / '2026-11-27_vidihand2_wrist/evidence/video.json'
    original_read = runner.read
    runner.read = lambda path: original_read(rect if Path(path).name == 'video.json' else path)
    images = output / 'images'
    images.mkdir()
    (output / 'hands').mkdir()
    for key, record in inputs['cases'].items():
        for eye, path in zip(SIDES, record['paths']):
            (images / f'{key}_{eye}.png').symlink_to(Path(path))

    def perspective(photo, cam, intrinsic, size, rotation):
        assert photo.shape[:2] == tuple(reversed(cam['official_opencv_fisheye_size']))
        y, x = np.indices(tuple(reversed(size)))
        rays = np.stack([x, y, np.ones_like(x)], -1).reshape(-1, 3) @ np.linalg.inv(intrinsic).T @ rotation.T
        uv, _ = cv2.fisheye.projectPoints(rays.reshape(-1, 1, 3).copy(), np.zeros(3), np.zeros(3),
                    np.asarray(cam['official_opencv_fisheye_K']), np.asarray(cam['official_opencv_fisheye_D']))
        uv[rays[:, 2] <= 1e-8] = -1.
        return cv2.remap(photo, uv.reshape(*reversed(size), 2).astype(np.float32), None, cv2.INTER_LINEAR)

    runner.prior.perspective = perspective
    runner.main()


def shaped_model(model, betas):
    neutral = model.layer['neutral']
    layer = copy(neutral)
    mesh_offset = torch.einsum('vck,k->vc', neutral.shapedirs[:, :, :10], torch.from_numpy(betas))
    layer._buffers = dict(neutral._buffers, v_template=neutral.v_template + mesh_offset)
    return SimpleNamespace(layer={'neutral': layer}, joint_idx=model.joint_idx, face=model.face)


def fill_unobserved_pixels(pixels, problem, joints):
    result = pixels(problem, joints)
    for name, mask in problem.masks.items():
        if not mask.any():
            result[name + '_px'] = 0.
    return result


def select_frames(output, shard, part, partitions):
    early = arm_modules()
    import fast_cpu
    import fit_arms
    import geometry_terms
    from measure_early_arm import pooled

    selector = load('forearm_selection', FOREARM)
    # The frozen RWfull DV10h comparison used the forearm gate with fold filtering disabled.
    selector.folds_pass = lambda candidate, reference: True
    geometry_terms.strict_intersections = fit_arms.strict_intersections = fast_cpu.intersections
    cases, paths, cfg, _ = body_cases(output, shard)
    early.gate.OUT = early.gate.RUN = early.src.OUT = output
    early.gate.cameras = lambda: paths
    base_model, camera = early.src.v3.ref.common.setup_model()
    physical_layer = base_model.layer['neutral'].eval()
    # Shape changes rest vertices and joints. The skinning and pose corrective arrays are shared.
    convert = geometry_terms.cone.as_t
    static = [physical_layer.lbs_weights.numpy(), physical_layer.posedirs.numpy()]
    shared = {(array.ctypes.data, array.shape): convert(array) for array in static}

    def convert_geometry(value):
        if isinstance(value, np.ndarray):
            cached = shared.get((value.ctypes.data, value.shape))
            if cached is not None:
                return cached
        return convert(value)

    geometry_terms.cone.as_t = convert_geometry
    cameras = [camera(path) for path in paths]
    faces = np.asarray(base_model.face, np.int32)
    hands = read(output / 'evidence/hands.json')
    assert hands['exit_status'] == 0
    directory = output / 'arms' / str(shard)
    info = read(directory / 'fit.json')
    assert info['pairs'] == list(cases) and sha(directory / 'checkpoints.npz') == info['parameters_sha256']
    with np.load(directory / 'checkpoints.npz', allow_pickle=False) as file:
        bank = dict(file)
    for index, (key, case) in enumerate(cases.items()):
        if index % partitions != part:
            continue
        receipt = output / 'selected' / f'{key}.json'
        result = receipt.with_suffix('.npz')
        if receipt.is_file():
            assert read(receipt)['file_sha256'] == sha(result)
            continue
        case_directory = directory / key
        case_directory.mkdir(exist_ok=True)
        local = Path(tempfile.mkdtemp(prefix='attempt-', dir=case_directory))
        print(key, 'started', flush=True)
        betas = case['pack']['betas']
        model = shaped_model(base_model, betas)
        layer = model.layer['neutral'].eval()
        # Archived routines compute geometry from template + betas. They receive an already shaped template.
        working = dict(case, pack=dict(case['pack'], betas=np.zeros_like(betas)))
        original, pack = working['body'], working['pack']
        mesh = lambda pose: early.src.mesh(layer, pose, pack)
        template = layer.v_template.detach().numpy()
        rest = (layer.J_regressor @ layer.v_template).detach().numpy().astype(float)
        parts = fit_arms.proj.groups(layer, faces)
        surface = fast_cpu.Surface(faces, parts, template, rest, mesh(original)[0])
        hinge = early.Hinge(rest, case['row']['points'], cameras, case['views'])
        problem = fit_arms.Problem(working, pack, model, camera, cfg, None, surface, hinge, True)
        ordinary_pixels = fit_arms.Problem.pixels
        problem.pixels = lambda joints: fill_unobserved_pixels(ordinary_pixels, problem, joints)

        def evaluate(pose):
            arm = fit_arms.ArmMesh(layer, pose, pack, {})
            return pooled(fast_cpu.evaluate_state(problem, surface, arm, pose), hinge.observations)

        metrics = {'original': evaluate(original)}
        slots = index + len(cases) * np.arange(len(early.MODES) * len(early.SEEDS))
        restarts = {str(step): bank[str(step)][slots] for step in early.CHECKPOINTS}
        for j, pose_range in enumerate(slots):
            mode = early.MODES[j // len(early.SEEDS)]
            if mode != 'hinge':
                continue
            for step in early.CHECKPOINTS:
                if not bank['valid_' + str(step)][pose_range]:
                    continue
                pose = original.copy()
                pose[:23] = restarts[str(step)][j]
                metrics[f'{mode}_{j % len(early.SEEDS)}_{step}'] = evaluate(pose)
        write(local / 'evaluation.json', dict(cases={key: dict(metrics=metrics)}))
        with (local / 'checkpoints.npz').open('xb') as handle:
            np.savez(handle, **restarts)

        # The existing forearm selector processes a single shaped case here.
        selector.OUT = local
        selector.load_baseline = lambda: ([working['row']], cfg, {})
        early.gate.inputs = lambda: ({key: working}, {})
        setup = early.src.v3.ref.common.setup_model
        early.src.v3.ref.common.setup_model = lambda: (model, camera)
        fit_arms.Problem.pixels = lambda problem, joints: fill_unobserved_pixels(ordinary_pixels, problem, joints)
        try:
            selector.select(0, local)
            archive = read(local / f'{key}_forearm.json')
            sample = hands['samples'][key]
            sides = [side for side in SIDES if sample[side]['status'] == 'WiLoR']
            receipts = early.gate.receipts_for_attachment(key, sample)
            means = layer.pose_mean.numpy().reshape(-1, 3)[25:]
            neutral = np.zeros((53, 3), np.float32)
            neutral[23:] = -means
            rest_hand = early.src.mesh(layer, neutral, dict(betas=np.zeros(10), global0=np.zeros(3)))[1]

            def attach(pose):
                if not sides:
                    return pose
                world = fit_arms.prior.fk(pose, pack, rest, layer.parents.numpy())[1]
                return early.src.attach(pose, layer, means, rest_hand, case['views'], receipts, key, world)[0]

            ranks = []
            for j, trial in enumerate(archive['trials']):
                if trial['passes']:
                    before, after = trial['body'], trial['hand']
                    wrists = [after['sides'][side]['wrist_local_deg'] for side in sides]
                    tie = before['sharp'] + after['sharp'] + .3*((before['plane'] or 0) + (after['plane'] or 0))
                    ranks.append((float(np.mean(wrists)) if wrists else 0., tie, j))
            selected, incoming = None, attach(original)
            for _, _, j in sorted(ranks):
                trial = archive['trials'][j]
                mode, seed, step = trial['start'].split('_')
                group = early.MODES.index(mode)*len(early.SEEDS) + int(seed)
                pose = original.copy()
                pose[:23] = restarts[step][group]
                for i, side in enumerate(SIDES):
                    elbow = fit_arms.elbow_model.Elbow(rest, i)
                    angles = elbow.decompose(fit_arms.mat(pose[17+i]))
                    twist = trial['target_twist']
                    angles[2] = archive['base']['elbow'][side]['twist_deg'] if twist == 'original' else twist
                    pose[17+i] = fit_arms.rv(elbow.compose(angles))
                attached = attach(pose)
                counts = fast_cpu.whole_counts(mesh(attached)[0], faces, parts)
                if all(value <= archive['whole_mesh_base'][name] for name, value in counts.items()):
                    selected, incoming = j, attached
                    break
            final, report = fast_cpu.select(selected, incoming, case=working, matched_hands=sides,
                             model=model, camera_type=camera, cameras=cameras, cfg=cfg, mesh=mesh, attach=attach)
        finally:
            early.src.v3.ref.common.setup_model = setup
            fit_arms.Problem.pixels = ordinary_pixels

        vertices, joints = mesh(final)
        loaded_mesh, loaded_joints = early.src.mesh(physical_layer, final, case['pack'])
        error = max(float(np.abs(vertices-loaded_mesh).max()), float(np.abs(joints-loaded_joints).max()))
        assert error < 5e-5
        result.parent.mkdir(exist_ok=True)
        staged = local / result.name
        with staged.open('xb') as handle:
            np.savez_compressed(handle, pose=final, betas=betas, global0=case['pack']['global0'], joints=loaded_joints)
        staged.replace(result)
        write(receipt, dict(pair=key, stage=report['status'], chosen=selected,
              matched=sides, file_sha256=sha(result), reload_max_m=error, body=case['body_result'],
              restarts_eligible=len(metrics)-1, exit_status=0))
        print(key, report['status'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('early', 'seed', 'hands', 'select'))
    parser.add_argument('output', type=Path)
    parser.add_argument('shard', type=int, nargs='?')
    parser.add_argument('part', type=int, nargs='?', default=0)
    parser.add_argument('partitions', type=int, nargs='?', default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    output = args.output.resolve()
    if args.stage == 'seed':
        wrist_seeds(output)
    elif args.stage == 'hands':
        predict_hands(output)
    elif args.stage == 'early':
        early_restarts(output, args.shard)
    else:
        sys.addaudithook(runpy.run_path(str(NETWORK_RUN / 'fit.py'))['v7'].exclude_references)
        select_frames(output, args.shard, args.part, args.partitions)


if __name__ == '__main__':
    main()
