"""Re-run Sapiens2 with the archived RW20000 checkpoint on frame 216."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from egosmplx_pipeline.io import read, sha, write


def main(root, source, output):
    sys.path.insert(0, str(root / 'runs/2026-12-03_rwfull'))
    from pose import BASE, Pose

    expected = read(root / 'runs/2026-11-17_rw-a20000-training/evidence/checkpoints.json')['sha256']
    weights = root / 'outputs/rw_a20000_training_20261117T152700444455Z/results/adapter_01.safetensors'
    weights_digest = sha(weights)
    assert weights_digest == expected['rw20000'] and sha(BASE) == expected['original']
    existing = read(source / 'detections.json')
    row = next(row for row in read(source / 'window.json')['pairs'] if row['pair'] == 'robo0216')
    native_ids = existing['native_ids']
    key = row['pair']
    assert len(native_ids) == len(set(native_ids)) == 12
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    model = Pose()
    model.load_weights(weights)
    model.model.eval()
    detections = {}
    for i, side in enumerate(('left', 'right')):
        path = source / 'images' / f'{key}_{side}.png'
        digest = sha(path)
        assert digest == existing['observations'][key][i]['image_sha256']
        image = cv2.imread(str(path))
        assert image is not None and image.shape == (1080, 1920, 3)
        points = model.predict(image)[native_ids]
        assert points.shape == (12, 2) and np.isfinite(points).all()
        detections[side] = dict(image_sha256=digest, xy=points.tolist())
    write(output / 'rw20000_predictions.json', dict(pair=key, native_ids=native_ids,
          rw20000_sha256=weights_digest, rwfull_sha256=existing['weights_sha256'],
          base_checkpoint_sha256=expected['original'], views=detections))
    print('Verified RW20000 weights and inferred the two original fisheye images', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repository', 'source', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    main(args.repository, args.source, args.output)
