"""Run one archived v10h selection, preserving the exact per-frame algorithm."""
import argparse
import hashlib
import inspect
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from egosmplx_pipeline.io import read, sha
from fit_clip import ROOT, install_baked_shape, load


def select(out, shard, key):
    sys.path.insert(0, str(out))
    import run_v10h as adapter

    sys.addaudithook(adapter.exclude_labels)
    install_baked_shape(out)
    policies = load('robo_frame_shape_policies',
                    ROOT/'runs/2026-12-09_robomocap_v10h_official22/fit22.py')
    method = adapter.load('robo_frame_body_v7', ROOT/'runs/2026-11-29_golden_d_v7/method.py')
    policies.use_head_projection(method.prev.base.fit.Problem)
    stages, legacy = adapter.pipeline(ROOT, out)
    legacy.arm_modules()
    sys.path.insert(0, str(stages.FAST))
    import fast_cpu

    path = Path(fast_cpu.__file__).resolve()
    manifest = read(ROOT/'configs/golden_d.2d-v10h.json')
    assert path == ROOT/manifest['implementation']
    expected = next(r['sha256'] for r in manifest['locked_files'] if r['path'] == manifest['implementation'])
    assert sha(path) == expected
    pose_path = out/'poses'/f'{key}.npz'
    row_path = out/'rows'/f'{key}.json'
    original = fast_cpu.select

    def save(*args, **kwargs):
        final, receipt = original(*args, **kwargs)
        case = kwargs['case']
        assert case['row']['pair'] == key
        temporary = pose_path.with_suffix('.frame.tmp')
        with temporary.open('xb') as stream:
            np.savez_compressed(stream, pose=final, **case['pack'])
        temporary.replace(pose_path)
        return final, receipt

    if not row_path.exists():
        # Narrow the existing adapter's key list. Leave each candidate calculation unchanged.
        source = inspect.getsource(adapter.select_candidates)
        assert source.count('names[part::2]') == 1
        env = dict(vars(adapter), requested_frame=key)
        exec(compile(source.replace('names[part::2]', '[requested_frame]'),
                     str(adapter.__file__), 'exec'), env)
        fast_cpu.select = save
        try:
            env['select_candidates'](ROOT, out, stages, legacy, shard, 0)
        finally:
            fast_cpu.select = original
    row = read(row_path)
    with np.load(pose_path, allow_pickle=False) as archived:
        assert hashlib.sha256(archived['pose'].tobytes()).hexdigest() == row['pose_sha256']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('shard', type=int)
    parser.add_argument('key')
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    select(args.out.resolve(), args.shard, args.key)
