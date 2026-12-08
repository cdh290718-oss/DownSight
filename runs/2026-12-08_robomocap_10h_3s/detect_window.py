"""Run the archived RWfull Sapiens2 weights on the selected RoboMoCap frames."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from egosmplx_pipeline.io import read, sha, write


def main(root, output):
    sys.path.insert(0, str(root / 'runs/2026-12-03_rwfull'))
    from data import CONFIG, NATIVE_IDS
    from pose import BASE, Pose

    training = root / 'outputs/rwfull_20261203T055147Z'
    checkpoint = training / 'adapter_01.safetensors'
    receipt = read(training / 'training.json')
    assert receipt['state'] == 'completed' and sha(checkpoint) == receipt['checkpoint_sha256']
    assert sha(BASE) == CONFIG['checkpoint_sha256']
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    pose = Pose()
    pose.load_weights(checkpoint)
    pose.model.eval()
    window = read(output / 'window.json')
    observations = {}
    for i, row in enumerate(window['pairs'], 1):
        pair = row['pair']
        observations[pair] = []
        for side in ('left', 'right'):
            filename = output / 'images' / f'{pair}_{side}.png'
            image = cv2.imread(str(filename))
            if image is None:
                raise OSError(f'Cannot open {pair} {side}')
            xy = np.asarray(pose.predict(image)[NATIVE_IDS])
            if not np.isfinite(xy).all():
                raise ValueError(f'Non-finite detector output at {pair} {side}')
            observations[pair].append(dict(xy=xy.tolist(), image_sha256=sha(filename)))
        if i % 10 == 0:
            print(f'Detected {i}/{len(window["pairs"])} stereo pairs', flush=True)
    write(output / 'detections.json', dict(weights_sha256=receipt['checkpoint_sha256'],
          native_ids=NATIVE_IDS.tolist(), observations=observations))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repository', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.repository, args.output)
