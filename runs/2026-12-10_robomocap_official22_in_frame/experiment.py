"""Compare the original official 22-point v10h with per-eye in-frame masking."""
import argparse
from collections import Counter
import inspect
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import torch

from egosmplx_pipeline.io import read, sha, write

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
SOURCE = ROOT / 'outputs/robomocap_v10h_official22_full_20261209'
PRIOR = RUN.parent / '2026-12-09_robomocap_v10h_official22_full'
sys.path[:0] = [str(SOURCE), str(PRIOR)]
import fit_clip as archive
from score_window import references


def install_spatial_seed(method):
    """Keep the v7 soft anchor when a single shoulder lacks stereo support."""
    prepare = method.prepare_row
    solver = method.archived.solver
    stereo = solver.stereo_joint

    def prepare_masked(item, cameras, rest):
        shoulder = next(p for p in item['points'] if p['name'] == 'R_Shoulder')
        if all(shoulder['valid']):
            return prepare(item, cameras, rest)
        assert shoulder['valid'] == [True, False]

        def with_one_shoulder(row, name, cams):
            if name != 'R_Shoulder':
                return stereo(row, name, cams)
            rotation = method.prev.base.shoulder_hip_recovery(row, cams, rest)
            opposite = stereo(row, 'L_Shoulder', cams)
            return opposite + rotation @ (rest[17] - rest[16])

        solver.stereo_joint = with_one_shoulder
        try:
            row, reason = prepare(item, cameras, rest)
        finally:
            solver.stereo_joint = stereo
        assert reason == 'missing bilateral landmarks' and row['points'][0]['valid'] == [True, False]
        return row, reason

    method.prepare_row = prepare_masked


def prepare_inputs(out):
    window = read(SOURCE / 'window.json')
    book = read(SOURCE / 'projection_summary.json')
    pairs = window['pairs']
    names = book['joint_names']
    order = book['joint_order_smplx']
    assert len(pairs) == book['pairs'] == 90 and len(names) == 22 and order[names.index('head')] == 15
    session = SOURCE / window['session']
    assert sha(session / 'cameras/poses.npz') == book['camera_pose_sha256']
    assert sha(session / 'motions/smplx.npz') == book['reference_motion_sha256']
    xyz, valid, _, indices, model_info = references(ROOT, session, pairs, order)
    assert valid.all() and model_info['reference_model_sha256'] == book['reference_model_sha256']
    old_scores = read(SOURCE / 'comparison.json')
    assert indices.tolist() == [row['reference_index'] for row in old_scores['rows']]

    for file in ('actions', 'images', 'window.json', 'camera_left.json', 'camera_right.json',
                 'prepare_window.py', 'score_window.py', 'run_v10h.py'):
        (out / file).symlink_to(SOURCE / file)
    cameras = [out / f'camera_{eye}.json' for eye in archive.SIDES]
    sizes = np.asarray([read(camera)['size'] for camera in cameras])
    receipts, masks = [], []
    for shard, digest in enumerate(book['body_input_sha256']):
        original = SOURCE / 'body' / f'input_{shard}.json'
        assert sha(original) == digest
        bundle = read(original)
        assert list(map(sha, map(Path, bundle['cameras']))) == list(map(sha, cameras))
        for item in bundle['items']:
            i = len(masks)
            pair = pairs[i]
            assert item['pair'] == pair['pair'] and item['left_to_right'] == pair['left_to_right']
            assert [p['name'] for p in item['points']] == names
            pixels = np.asarray([p['xy'] for p in item['points']], dtype=float).transpose(1, 0, 2)
            positive = np.stack([view[i, :, 2] > 0 for view in xyz])
            inside = ((pixels >= 0) & (pixels < sizes[:, None])).all(axis=-1)
            good = positive & np.isfinite(pixels).all(axis=-1) & inside
            for j, obs in enumerate(item['points']):
                assert obs['valid'] == [True, True]
                obs['valid'] = good[:, j].tolist()
                obs['xy'] = [uv if keep else [0., 0.] for keep, uv in zip(obs['valid'], obs['xy'])]
            masks.append(dict(frame=pair['left_frame'], pair=item['pair'],
                              rejected={eye: [n for n, keep in zip(names, good[e]) if not keep]
                                        for e, eye in enumerate(archive.SIDES)},
                              single_shoulder_seed=not bool(good[:, names.index('R_Shoulder')].all())))
        bundle['cameras'] = list(map(str, cameras))
        path = out / 'body' / f'input_{shard}.json'
        write(path, bundle)
        receipts.append(sha(path))
    assert len(masks) == len(pairs)
    rejected = {eye: dict(Counter(n for row in masks for n in row['rejected'][eye]))
                for eye in archive.SIDES}
    assert rejected == {eye: book['samples'][eye]['outside_or_behind_per_joint'] for eye in archive.SIDES}
    evidence = dict(rule='finite; optical depth > 0; 0 <= x < width; 0 <= y < height; per eye',
                    pairs=len(pairs), joint_order_smplx=order, joint_names=names,
                    eligible_eye_observations=len(pairs) * len(names) * len(archive.SIDES),
                    rejected_per_eye_and_joint=rejected,
                    accepted_eye_observations=len(pairs) * len(names) * len(archive.SIDES)
                    - sum(sum(counts.values()) for counts in rejected.values()),
                    reference_motion_sha256=book['reference_motion_sha256'],
                    reference_model_sha256=book['reference_model_sha256'],
                    camera_pose_sha256=book['camera_pose_sha256'],
                    window_sha256=sha(SOURCE / 'window.json'),
                    original_input_sha256=book['body_input_sha256'],
                    masked_input_sha256=receipts, frames=masks)
    write(out / 'mask.json', evidence)
    write(out / 'projection_summary.json', dict(book, mask_sha256=sha(out / 'mask.json')))
    write(out / 'evidence/inputs.json', read(SOURCE / 'evidence/inputs.json'))
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    write(out / 'verification.json', dict(revision=commit, worktree_dirty=True))
    print(f"Prepared {len(masks)} pairs, masked {rejected}", flush=True)


def select_frame(adapter, out, shard, key):
    """Run the existing selector for one key with its original shard indexing."""
    input_path = out / 'body' / f'input_{shard}.json'
    entries = [item for item in read(input_path)['items'] if item['pair'] == key]
    assert len(entries) == 1
    assert (out / str(shard) / 'v9h' / f'{key}_forearm.json').is_file()
    fn = adapter.select_candidates
    source = inspect.getsource(fn)
    assert source.count('names[part::2]') == 1
    env = dict(vars(adapter), frame_key=key)
    exec(compile(source.replace('names[part::2]', '[frame_key]'), str(adapter.__file__), 'exec'), env)
    read_all = archive.read
    archive.read = lambda path: dict(items=entries) if path == input_path else read_all(path)
    adapter.select_candidates = env['select_candidates']
    try:
        return archive.select(adapter, out, shard, 0)
    finally:
        adapter.select_candidates = fn
        archive.read = read_all


def worker(stage, out, shard=None, part=None, key=None):
    import run_v10h as adapter

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if stage == 'prepare':
        return prepare_inputs(out)
    if stage == 'score_core':
        from score_window import compare
        return compare(ROOT, out)
    if stage == 'render':
        renderer = archive.load('robo_in_frame_render', PRIOR / 'render_raw.py')
        renderer.VIDEO = 'robomocap_v10h_official22_in_frame_raw'
        return renderer.render(out)
    sys.addaudithook(adapter.exclude_labels)
    if stage == 'body':
        method = adapter.load('robo_in_frame_v7', ROOT / 'runs/2026-11-29_golden_d_v7/method.py')
        fit = archive.load('robo_in_frame_observation_layout', archive.SINGLE / 'fit22.py')
        install_spatial_seed(method)
        fit.extend_body_row(method)
        method.render_selected = lambda *args: None
        sys.addaudithook(method.exclude_references)
        return method.run(out / 'body' / f'input_{shard}.json', out / 'body' / str(shard))
    if stage == 'select':
        if key is not None:
            return select_frame(adapter, out, shard, key)
        return archive.select(adapter, out, shard, part)
    stages, legacy = adapter.pipeline(ROOT, out)
    if stage == 'seed':
        return adapter.seed(out, legacy)
    if stage == 'hands':
        return legacy.hands()
    if stage == 'early':
        return stages.early(shard)
    raise ValueError(stage)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'body', 'seed', 'hands', 'early', 'select', 'score_core', 'render'))
    parser.add_argument('out', type=Path)
    parser.add_argument('--shard', type=int)
    parser.add_argument('--part', type=int, choices=(0, 1))
    parser.add_argument('--key')
    args = parser.parse_args()
    sys.exit(worker(args.stage, args.out.resolve(), args.shard, args.part, args.key))
