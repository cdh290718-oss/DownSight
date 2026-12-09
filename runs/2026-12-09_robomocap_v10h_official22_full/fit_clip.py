"""Bind the 22-point experiment to the complete RoboMoCap stereo window."""
import argparse
from collections import Counter
import hashlib
import importlib.util
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from egosmplx_pipeline.io import read, sha, write

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'outputs/robomocap_10h_3s_20261208'
SINGLE = ROOT / 'runs/2026-12-09_robomocap_v10h_official22'
SIDES = ('left', 'right')
SHARD_SIZE = 10


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(out, adapter):
    from score_window import JOINTS, references
    from smplx.joint_names import JOINT_NAMES

    projection = load('robo_full_projection', SINGLE / 'prepare.py')
    window = read(ARCHIVE / 'window.json')
    rows = window['pairs']
    assert [r['left_frame'] for r in rows] == list(range(149, 239))
    reference = read(ARCHIVE / 'comparison.json')
    names = reference['joint_names']
    core = [JOINTS[name] for name in names]
    extra = [i for i in range(22) if i not in core]
    order = core + extra
    assert len(core) == 12 and len(extra) == 10 and sorted(order) == list(range(22))
    target_names = names + [JOINT_NAMES[i] for i in extra]
    session = ARCHIVE / window['session']
    views, valid, delta, indices, model_info = references(ROOT, session, rows, order)
    assert valid.all() and len(valid) == 90
    assert indices.tolist() == [r['reference_index'] for r in reference['rows']]
    assert model_info['reference_model_sha256'] == reference['summary']['reference_model_sha256']
    source = read(ARCHIVE / 'evidence/inputs.json')

    (out / 'actions').symlink_to(ARCHIVE / 'actions', target_is_directory=True)
    (out / 'images').symlink_to(ARCHIVE / 'images', target_is_directory=True)
    camera_paths, pixel, ranges = [], [], {}
    for points, side, expected in zip(views, SIDES, source['cameras']):
        cam_path = out / f'camera_{side}.json'
        cam_path.symlink_to(ARCHIVE / cam_path.name)
        assert sha(cam_path) == expected
        camera_paths.append(cam_path)
        camera = read(cam_path)
        samples = [projection.signed_fisheye(frame, camera) for frame in points]
        xy, angles = (np.stack(values) for values in zip(*samples))
        assert np.isfinite(xy).all() and (angles < 1.8).all()
        z = points[:, :, 2]
        assert (z[:, np.asarray(order) != 15] > 0).all()
        in_sensor = ((xy >= 0) & (xy < camera['size'])).all(axis=2) & (z > 0)
        pixel.append(xy)
        ranges[side] = dict(
            inset_count=int(in_sensor.sum()),
            outside_or_behind_per_joint=dict((name, int((~mask).sum()))
                                             for name, mask in zip(target_names, in_sensor.T)
                                             if not mask.all()),
        )

    method = adapter.load('robo_full_prepare_v7', ROOT / 'runs/2026-11-29_golden_d_v7/method.py')
    model, camera_type = method.prev.ref.common.setup_model()
    layer = model.layer['neutral']
    rest = (layer.J_regressor @ layer.v_template).detach().numpy()
    cameras = [camera_type(p) for p in camera_paths]
    fit = load('robo_full_fit_policies', SINGLE / 'fit22.py')
    fit.extend_body_row(method)
    items, cases = [], {}
    for i, row in enumerate(rows):
        key = row['pair']
        images = [out / 'images' / f'{key}_{side}.png' for side in SIDES]
        hashes = list(map(sha, images))
        assert hashes == source['cases'][key]['images']
        points = []
        for k, native in enumerate(order):
            item = dict(name=target_names[k], valid=[True, True],
                        xy=[view[i, k].tolist() for view in pixel])
            if k >= len(core):
                item['native_index'] = native
            points.append(item)
        item = dict(pair=key, images=list(map(str, images)), points=points,
                    left_to_right=row['left_to_right'])
        prepared, _ = method.prepare_row(item, cameras, rest)
        assert len(prepared['points']) == 22
        items.append(item)
        cases[key] = dict(paths=list(map(str, images)), images=hashes)
    batches = [items[i:i + SHARD_SIZE] for i in range(0, len(items), SHARD_SIZE)]
    files = []
    for i, batch in enumerate(batches):
        path = out / 'body' / f'input_{i}.json'
        write(path, dict(items=batch, cameras=list(map(str, camera_paths))))
        files.append(sha(path))
    write(out / 'window.json', window)
    write(out / 'evidence/inputs.json', dict(cases=cases, cameras=list(map(sha, camera_paths)),
          joint_names=names, shards=len(batches), seed_failures={}, detection_sha256=None))
    proof = dict(pairs=len(items), shards=len(batches), joint_names=target_names,
                 joint_order_smplx=order, frame_ids=[r['left_frame'] for r in rows], samples=ranges,
                 reference_time_delta_max_ms=float(delta.max()), body_input_sha256=files,
                 reference_motion_sha256=sha(session / 'motions/smplx.npz'),
                 camera_pose_sha256=sha(session / 'cameras/poses.npz'), **model_info)
    write(out / 'projection_summary.json', proof)
    write(out / 'verification.json', dict(revision='15dfcb9bcbe016e54c735f5c905cf60ffb3931e6'))
    print(f"Preflight accepted {len(items)}/{len(rows)} stereo seeds in {len(batches)} shards.", flush=True)
    print(ranges, flush=True)


def select(adapter, out, shard, part):
    stages, legacy = adapter.pipeline(ROOT, out)
    legacy.arm_modules()
    sys.path.insert(0, str(stages.FAST))
    import fast_cpu

    manifest = read(ROOT / 'configs/golden_d.2d-v10h.json')
    assert Path(fast_cpu.__file__).resolve() == ROOT / manifest['implementation']
    expected = next(item['sha256'] for item in manifest['locked_files']
                    if item['path'] == manifest['implementation'])
    assert sha(fast_cpu.__file__) == expected
    original = fast_cpu.select

    def capture(*args, **kwargs):
        final, receipt = original(*args, **kwargs)
        case = kwargs['case']
        key = case['row']['pair']
        target = out / 'poses' / f'{key}.npz'
        temporary = target.with_suffix('.tmp')
        with temporary.open('xb') as stream:
            np.savez_compressed(stream, pose=final, **case['pack'])
        temporary.replace(target)
        return final, receipt

    fast_cpu.select = capture
    try:
        adapter.select_candidates(ROOT, out, stages, legacy, shard, part)
    finally:
        fast_cpu.select = original
    keys = [x['pair'] for x in read(out / 'body' / f'input_{shard}.json')['items']]
    for key in keys[part::2]:
        row = read(out / 'rows' / f'{key}.json')
        with np.load(out / 'poses' / f'{key}.npz', allow_pickle=False) as pose:
            assert hashlib.sha256(pose['pose'].tobytes()).hexdigest() == row['pose_sha256']


def run(stage, out, shard, part):
    sys.path.insert(0, str(out))
    import run_v10h as adapter

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if stage == 'prepare':
        prepare(out, adapter)
        return
    sys.addaudithook(adapter.exclude_labels)
    if stage == 'hands':
        _, legacy = adapter.pipeline(ROOT, out)
        legacy.hands()
        return
    if stage == 'seed':
        _, legacy = adapter.pipeline(ROOT, out)
        adapter.seed(out, legacy)
        return
    method = adapter.load('robo_full_body_v7', ROOT / 'runs/2026-11-29_golden_d_v7/method.py')
    fit = load('robo_full_fit_policies', SINGLE / 'fit22.py')
    fit.use_head_projection(method.prev.base.fit.Problem)
    if stage == 'body':
        fit.extend_body_row(method)
        method.render_selected = lambda *args: None
        sys.addaudithook(method.exclude_references)
        sys.exit(method.run(out / 'body' / f'input_{shard}.json', out / 'body' / str(shard)))
    if stage == 'early':
        stages, _ = adapter.pipeline(ROOT, out)
        stages.early(shard)
    else:
        select(adapter, out, shard, part)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'body', 'seed', 'hands', 'early', 'select'))
    parser.add_argument('out', type=Path)
    parser.add_argument('--shard', type=int)
    parser.add_argument('--part', type=int, choices=(0, 1))
    args = parser.parse_args()
    run(args.stage, args.out.resolve(), args.shard, args.part)
