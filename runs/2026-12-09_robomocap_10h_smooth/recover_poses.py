"""Save the exact pose parameters used by the previous scored render."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch


def recover(root, source, destination):
    sys.path.insert(0, str(source / 'video_comparison_20261209'))
    import render_comparison as original

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    replay = original.recover
    captured = []

    def capture(row, case, *args):
        final, digest = replay(row, case, *args)
        captured.append((final.copy(), case['pack']['global0'].copy(),
                         case['pack']['betas'].copy(), case['body'][21].copy(), digest))
        return final, digest

    original.recover = capture
    original.render_floor_views = lambda *args: None
    rows = []
    for _, _, row in original.frames(root, source):
        rows.append(row)
        if len(rows) % 15 == 0:
            print(f'Verified {len(rows)}/90 original poses', flush=True)
    pose, global0, betas, heading_delta, digests = map(np.stack, zip(*captured))
    assert [row['pose_sha256'] for row in rows] == digests.tolist()
    assert [row['frame'] for row in rows] == list(range(149, 239))
    with (destination / 'verified_poses.npz').open('xb') as stream:
        np.savez_compressed(stream, pose=pose, global0=global0, betas=betas, heading_delta=heading_delta,
                            pose_sha256=digests, frames=[row['frame'] for row in rows],
                            times=[row['t_s'] for row in rows])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repository', 'source', 'destination'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    recover(args.repository, args.source, args.destination)
