"""Evaluate the exact 318-channel initialization before RoboMoCap training."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

from egosmplx_pipeline.io import read, sha, write


ROOT = Path(__file__).resolve().parents[2]
TRAIN_RUN = ROOT / 'runs/2026-12-10_robomocap_sapiens2_22_training'


def main(data_dir, out):
    sys.path.insert(0, str(TRAIN_RUN))
    import train as protocol

    sys.path.insert(0, str(protocol.BASELINE))
    from pose import BASE, REPO, Pose

    assert torch.cuda.is_available()
    if 'EPOCH0_GPU_MEMORY_FRACTION' in os.environ:
        torch.cuda.set_per_process_memory_fraction(float(os.environ['EPOCH0_GPU_MEMORY_FRACTION']))
    torch.manual_seed(protocol.SEED)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)

    mapping = read(data_dir / 'joint_mapping.json')['mapping']
    channels = np.asarray([joint['channel'] for joint in mapping])
    assert len(set(channels)) == 22 and (channels < 308).sum() == 12
    pose = Pose()
    adapter = protocol.expand_head(pose)
    pose.model.eval().requires_grad_(False)
    sets, dataset_hash = protocol.read_sets(data_dir, pose, channels, smoke=False)

    metrics = {}
    elapsed = {}
    for split in ('val', 'test'):
        print(f'Evaluating {split}: {len(sets[split].images)} images', flush=True)
        start = time.monotonic()
        result = protocol.evaluate(pose, sets[split], mapping)
        elapsed[split] = time.monotonic() - start
        metrics[split] = result
        write(out / f'{split}_rmse.json', result)
        print(f'{split}: original 12 {result["original12"]["rmse_px"]:.4f} px; '
              f'all valid {result["total"]["rmse_px"]:.4f} px ({elapsed[split]:.1f} s)', flush=True)

    def revision(repo):
        return subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()

    write(out / 'metrics.json', dict(
        exit_status=0, source='rw20000_exact_pre_robomocap_initialization', optimizer_steps=0,
        seed=protocol.SEED, batch=protocol.BATCH, autocast='bfloat16',
        added_channels='random_initialization', native_channels=308,
        image_counts={key: len(sets[key].images) for key in metrics},
        elapsed_seconds=elapsed, cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        dataset_sha256=dataset_hash, mapping_sha256=sha(data_dir / 'joint_mapping.json'),
        baseline_sha256=sha(BASE), adapter_sha256=sha(adapter),
        script_sha256=sha(Path(__file__)), training_protocol_sha256=sha(Path(protocol.__file__)),
        initialization_sha256=sha(protocol.PREFLIGHT_RUN / 'smoke.py'),
        execution_head=revision(ROOT), sapiens_code_head=revision(REPO),
        worktree_dirty=bool(subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'])),
        **metrics,
    ))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    data_dir, out = args.data_dir.resolve(), args.out.resolve()
    for directory in (data_dir, out):
        directory.relative_to(ROOT / 'outputs')
    if data_dir == out or (out / 'metrics.json').exists():
        parser.error('use a separate output directory without existing metrics')
    out.mkdir(parents=True, exist_ok=True)
    main(data_dir, out)
