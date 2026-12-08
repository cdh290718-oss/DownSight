"""Bind archived Golden D v10h stages to a calibrated RoboMoCap window."""

import argparse
import importlib.util
import inspect
from pathlib import Path
import sys
from time import monotonic

import cv2
import numpy as np
import torch

from egosmplx_pipeline.io import read, sha, write


SIDES = ('left', 'right')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exclude_labels(event, args):
    if event == 'open' and args and isinstance(args[0], str) and Path(args[0]).name == 'smplx.npz':
        raise PermissionError('The official reference is reserved for evaluation')


def make_inputs(root, output, shard_size):
    v7 = load('robo_v7', root / 'runs/2026-11-29_golden_d_v7/method.py')
    common = v7.prev.ref.common
    model, camera_type = common.setup_model()
    rest = (model.layer['neutral'].J_regressor @ model.layer['neutral'].v_template).detach().numpy()
    cameras = [output / f'camera_{side}.json' for side in SIDES]
    models = [camera_type(path) for path in cameras]
    sizes = np.asarray([read(path)['size'] for path in cameras])
    detected = read(output / 'detections.json')
    name_to_index = dict(zip(detected['native_ids'], range(len(detected['native_ids']))))
    detector_ids = v7.prev.mapping()
    assert len(detector_ids) == len(common.OBS)
    window_rows = read(output / 'window.json')['pairs']
    cases, ready, failures = {}, [], {}
    for row in window_rows:
        key = row['pair']
        paths = [output / 'images' / f'{key}_{side}.png' for side in SIDES]
        data = detected['observations'][key]
        hashes = [sha(path) for path in paths]
        assert hashes == [view['image_sha256'] for view in data]
        pixels = np.asarray([view['xy'] for view in data])
        points = []
        for idx, detector_id in zip(common.OBS, detector_ids):
            xy = pixels[:, name_to_index[detector_id]]
            valid = ((xy >= 0) & (xy < sizes)).all(axis=1)
            points.append(dict(name=common.NAMES[idx], xy=xy.tolist(), valid=valid.tolist()))
        item = dict(pair=key, images=list(map(str, paths)), left_to_right=row['left_to_right'], points=points)
        try:
            v7.prepare_row(item, models, rest)
        except (AssertionError, ValueError, np.linalg.LinAlgError) as exc:
            failures[key] = str(exc) or type(exc).__name__
            continue
        ready.append(item)
        cases[key] = dict(paths=list(map(str, paths)), images=hashes)
    if not ready:
        raise RuntimeError('The archived body seed rejected all 90 stereo pairs')
    bundles = [ready[i:i + shard_size] for i in range(0, len(ready), shard_size)]
    for i, rows in enumerate(bundles):
        write(output / 'body' / f'input_{i}.json', dict(items=rows, cameras=list(map(str, cameras))))
    write(output / 'evidence/inputs.json', dict(cases=cases, seed_failures=failures, shards=len(bundles),
          cameras=list(map(sha, cameras)), detection_sha256=detected['weights_sha256'],
          joint_names=[common.NAMES[i] for i in common.OBS]))
    print(f'v7 seed accepted {len(ready)}/{len(window_rows)} pairs in {len(bundles)} shards', flush=True)


def pipeline(root, output):
    history = root / 'runss/2026-12-03_v9h_cpu_validation200'
    sys.path.insert(0, str(history))
    import stages

    legacy = stages.load('robo_legacy', root / 'runs/2026-12-03_v9h_v9_dv3_rw100/evaluate.py')
    stages.OUT = legacy.OUT = output
    stages.BODY = legacy.BODY = output / 'body'
    stages.previous = lambda: legacy
    return stages, legacy


def seed(output, legacy):
    early = legacy.arm_modules()
    source = early.gate.seed
    sys.modules[source.__module__].OUT = sys.modules[source.__module__].RUN = output
    model, _ = early.src.v3.ref.common.setup_model()
    cases, receipts = {}, []
    for shard in range(read(output / 'evidence/inputs.json')['shards']):
        current, _, folder = legacy.cases_for(shard)
        cases.update(current)
        receipts.append(dict(shard=shard, poses_sha256=sha(folder / 'selected.npz'),
                             prepared_sha256=sha(folder / 'prepared.json')))
    source(model.layer['neutral'].eval(), cases, receipts)


def select_candidates(root, output, stages, legacy, shard, part):
    early, cases, _, dest, _, _ = legacy.bind(shard)
    stages.handle_unobserved_pixel_groups()
    geometry, fit_arms = sys.modules['geometry_terms'], sys.modules['fit_arms']
    sys.path.insert(0, str(stages.FAST))
    from collision_cpu import intersections
    geometry.strict_intersections = fit_arms.strict_intersections = intersections
    legacy.cache_smplx_conversion(geometry)
    selector = load('robo_forearm', root / 'runss/2026-12-02_arm_fold_tolerance/selector.py')
    selector.folds_pass = lambda candidate, reference: True
    evaluations = read(dest / 'evaluation.json')
    names = list(cases)
    with np.load(dest / 'checkpoints.npz') as checkpoints:
        for i, key in enumerate(names):
            metrics = evaluations['cases'][key]['metrics']
            for label in list(metrics):
                if label == 'original':
                    continue
                mode, restart, step = label.split('_')
                group = early.MODES.index(mode) * len(early.SEEDS) + int(restart)
                if not checkpoints['valid_' + step][i + len(names) * group]:
                    del metrics[label]
    hands = read(output / 'evidence/hands.json')
    assert hands['exit_status'] == 0 and set(cases) <= set(hands['samples'])
    overrides = {dest / 'evaluation.json': evaluations, dest / 'evidence/hands.json': hands}
    old_read = selector.read
    selector.read = lambda path: overrides[path] if path in overrides else old_read(path)
    plain_attach = early.src.attach

    def attach(*args, **kwargs):
        early.src.OUT = output
        return plain_attach(*args, **kwargs)

    early.src.attach = attach
    trials = dest / 'v9h'
    trials.mkdir(exist_ok=True)
    rows = output / 'rows'
    rows.mkdir(exist_ok=True)
    selected_keys = [key for key in names[part::2] if not (rows / (key + '.json')).exists()]
    if not selected_keys:
        return
    for key in selected_keys:
        if not (trials / (key + '_forearm.json')).exists():
            selector.select(names.index(key), trials)
            print('Forearm', key, flush=True)
    rw = load('robo_cpu_final', stages.PUBLISHED)
    rw.OUT, rw.BODY, rw.bind = output, output / 'body', legacy.bind
    source = inspect.getsource(rw.main)
    truth_line = "    truth = read(src.v3.prev.ref.SOURCE/'reference.json')\n"
    assert source.count(truth_line) == 1
    source = source.replace(truth_line, '')
    start = source.index("        target = np.asarray(truth[key]['gt'])[obs]")
    end = source.index('        print(key,receipt', start)
    source = source[:start] + """        row = dict(key=key, choice=selected, status=receipt['status'], matched=sides,
                   joints_left_m=joints.tolist(), seconds=monotonic()-start,
                   pose_sha256=__import__('hashlib').sha256(final.tobytes()).hexdigest())
        write_result(target_file, row)
""" + source[end:]
    env = dict(vars(rw), write_result=write)
    exec(compile(source, str(stages.PUBLISHED), 'exec'), env)
    env['main'](argparse.Namespace(shard=shard, output=rows, keys=selected_keys, reference=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repository', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('stage', choices=('prepare', 'body', 'early', 'seed', 'hands', 'select'))
    parser.add_argument('--shard', type=int)
    parser.add_argument('--part', type=int)
    parser.add_argument('--shard-size', type=int, default=10)
    args = parser.parse_args()
    root, output, stage = args.repository, args.output, args.stage
    sys.addaudithook(exclude_labels)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if stage == 'prepare':
        make_inputs(root, output, args.shard_size)
    elif stage == 'body':
        previous = load('robo_fit', root / 'runs/2026-12-04_rwfull_validation/stage.py')
        sys.exit(previous.fit(output, 'v7', args.shard))
    else:
        stages, legacy = pipeline(root, output)
        if stage == 'seed':
            seed(output, legacy)
        elif stage == 'hands':
            path = output / 'evidence/inputs.json'
            inputs = read(path)
            calibrated = [sha(output / f'camera_{side}.json') for side in SIDES]
            if 'cameras' not in inputs and inputs.get('cameras_sha256') == calibrated:
                inputs['cameras'] = inputs.pop('cameras_sha256')
                write(path, inputs)
            assert inputs['cameras'] == calibrated
            legacy.hands()
        elif stage == 'early':
            stages.early(args.shard)
        else:
            select_candidates(root, output, stages, legacy, args.shard, args.part)


if __name__ == '__main__':
    main()
