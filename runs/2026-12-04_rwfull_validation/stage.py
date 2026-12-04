"""Bind new validation observations to the archived DV3 and v10h fit stages."""
import argparse
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from egosmplx_pipeline.io import read, sha, write

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
HISTORY = ROOT / 'runss/2026-12-03_v9h_cpu_validation200'
ARCHIVE = ROOT / 'outputs/stereo_wrist_candidates_20261123'
MANIFEST = ROOT / 'outputs/rw_a20000_dataset_20261117/validation.json'
OLD_SCORES = ROOT / 'runs/2026-11-23_fullbody_joint_candidates/evidence/validation_results.json'
SHARDS = 16


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def method():
    return load('v7_body', ROOT / 'runs/2026-11-29_golden_d_v7/method.py')


def prepare(out):
    v7 = method()
    prev = v7.prev
    inputs = read(out / 'detections.json')
    archived = ARCHIVE / 'validation_fit/prepared.json'
    hashes = read(ROOT / 'runs/2026-11-23_stereo_wrist_candidates/evidence/splits.json')['hashes']
    assert sha(archived) == hashes['validation_prepared']
    assert sha(MANIFEST) == hashes['validation_manifest'] == inputs['manifest_sha256']
    snapshots = read(archived)['items']
    pairs = prev.pair_images(MANIFEST)
    pose_indices = {j: k for k, j in enumerate(inputs['native_ids'])}
    cameras = list(prev.ref.camera_files())
    adapters = [read(cam)['input_adapter'] for cam in cameras]
    photos, dv3_rows = {}, {}
    bundles = [[] for _ in range(SHARDS)]
    assert len(snapshots) == len(pairs) == 200
    for i, (row, eyes) in enumerate(zip(snapshots, pairs)):
        key = 'val{:03d}'.format(i+1)
        assert row['pair'] == key and [eye['view'] for eye in eyes] == ['left', 'right']
        paths = [MANIFEST.parent / eye['image'] for eye in eyes]
        hashes_rgb = [sha(path) for path in paths]
        assert hashes_rgb == [eye['image_sha256'] for eye in eyes]
        new = [inputs['observations'][eye['id']] for eye in eyes]
        assert hashes_rgb == [x['image_sha256'] for x in new]
        for p, native in zip(row['points'], prev.mapping()):
            assert p['valid'] == [bool(eye['keypoints308_supervision_mask'][native]) for eye in eyes]
            p['xy'] = [(np.asarray(pred['xy'][pose_indices[native]]) * adapt['scale'] +
                        adapt['offset']).tolist() for pred, adapt in zip(new, adapters)]
        photos[key] = dict(paths=list(map(str, paths)), images=hashes_rgb, subject=eyes[0]['subject'])
        right = row['inputs']['views']['right']['camera']['left_to_view']
        bundles[i % SHARDS].append(dict(pair=key, images=list(map(str, paths)), left_to_right=right,
                    points=[{name: p[name] for name in ('name', 'xy', 'valid')} for p in row['points']]))
        dv3_rows[key] = row
    for i, bundle in enumerate(bundles):
        write(out / 'body' / ('input_{}.json'.format(i)), dict(cameras=list(map(str, cameras)), items=bundle))
    write(out / 'dv3_inputs.json', dv3_rows)
    write(out / 'evidence/inputs.json', dict(cases=photos, cameras=list(map(sha, cameras)),
          manifest_sha256=sha(MANIFEST), prepared_sha256=sha(archived),
          protocol_sha256=sha(v7.PROTOCOL), checkpoint_sha256=inputs['weights_sha256']))
    print('Prepared both methods on {} frozen pairs'.format(len(photos)), flush=True)


def fit(out, which, shard):
    v7 = method()
    # Scoring uses the archived references in a separate process.
    sys.addaudithook(v7.exclude_references)
    v7.render_selected = lambda *args: None
    if which == 'dv3':
        official = read(out / 'dv3_inputs.json')
        def prepare_row(item, cams, rest):
            row = official[item['pair']]
            seed, reason = v7.prev.base.trial.body_seed(row, cams)
            if reason:
                seed = v7.prev.base.shoulder_hip_recovery(row, cams, rest)
            row['initial_body_rotation'] = seed.tolist()
            return row, reason
        v7.prepare_row = prepare_row
        destination = out / 'dv3' / str(shard)
    else:
        destination = out / 'body' / str(shard)
    source = out / 'body' / ('input_{}.json'.format(shard))
    return v7.run(source, destination)


def hand_stage(out, which, shard, part):
    sys.path.insert(0, str(HISTORY))
    import stages
    stages.OUT, stages.BODY = out, out / 'body'
    if which == 'early':
        stages.early(shard)
    elif which == 'seed':
        stages.seed()
    elif which == 'hands':
        stages.previous().hands()
    else:
        stages.generate_and_score(shard, part)


def summarize(out):
    from collections import Counter
    v7 = method()
    prev = v7.prev
    hashes = read(out / 'evidence/inputs.json')
    truth_path = ARCHIVE / 'validation_truth.json'
    baseline = read(OLD_SCORES)
    assert sha(truth_path) == baseline['truth_sha256']
    truth = read(truth_path)
    model, _ = prev.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    indices = np.asarray(prev.ref.common.NATIVE_IDS)[prev.ref.common.OBS]
    obs = prev.ref.common.OBS
    rows = {}
    for folder in sorted((out / 'dv3').iterdir()):
        selection = read(folder / 'selection.json')
        assert selection['exit_status'] == 0 and selection['selected_sha256'] == sha(folder / 'selected.npz')
        with np.load(folder / 'selected.npz', allow_pickle=False) as poses:
            for item in selection['rows']:
                key = item['pair']
                assert key not in rows and item['status'] == 'ok'
                target = np.asarray(truth[key]['gt'])[obs]
                joints = prev.ref.full_joints(poses, layer, item['index'])[indices]
                error = 1000 * np.linalg.norm(joints - target, axis=1)
                pa = 1000 * np.linalg.norm(prev.align(joints, target) - target, axis=1)
                v10h = read(out / 'rows' / (key + '.json'))
                assert v10h['key'] == key and np.isfinite(error).all() and np.isfinite(pa).all()
                rows[key] = dict(subject=truth[key]['subject'],
                                 dv3=dict(nonpa_mm=float(error.mean()), pa_mm=float(pa.mean()),
                                          joint_errors_mm=error.tolist(), joint_pa_mm=pa.tolist(),
                                          choice=item['choice']), dv10h=v10h)
    hands = read(out / 'evidence/hands.json')
    assert set(rows) == set(truth) == set(hashes['cases']) == set(hands['samples']) and len(rows) == 200
    metrics = ('nonpa_mm', 'pa_mm')
    methods = ('dv3', 'dv10h')
    def aggregate(keys):
        return {m: {k: float(np.mean([rows[x][m][k] for x in keys])) for k in metrics} for m in methods}
    subjects = sorted({r['subject'] for r in rows.values()})
    results = dict(pairs=len(rows), summary=aggregate(rows),
                   per_subject={s: aggregate([k for k,r in rows.items() if r['subject']==s]) for s in subjects},
                   dv10h_status=dict(Counter(r['dv10h']['status'] for r in rows.values())),
                   matched_hands=dict(Counter(str(len(r['dv10h']['matched'])) for r in rows.values())),
                   checkpoint_sha256=hashes['checkpoint_sha256'], wilor_checkpoints_sha256=hands['weights'],
                   manifest_sha256=hashes['manifest_sha256'], truth_sha256=sha(truth_path),
                   historical_rw20000=read(HISTORY/'evidence/results.json')['summary'], rows=rows)
    write(out / 'results.json', results)
    public = dict(results, detection={k:v for k,v in read(out/'detections.json').items() if k!='observations'})
    write(RUN / 'evidence/results.json', public)
    print(public['summary'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('stage', choices=('prepare','dv3','v7','seed','hands','early','score','summarize'))
    parser.add_argument('shard', type=int, nargs='?')
    parser.add_argument('part', type=int, nargs='?')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if args.stage == 'prepare':
        prepare(args.output)
    elif args.stage in ('dv3', 'v7'):
        sys.exit(fit(args.output, args.stage, args.shard))
    elif args.stage == 'summarize':
        summarize(args.output)
    else:
        hand_stage(args.output, args.stage, args.shard, args.part)


if __name__ == '__main__':
    main()
