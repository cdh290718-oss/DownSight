"""Generate RWfull observations only for the fixed validation manifest."""
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
sys.path.insert(0, str(RUN.parent / '2026-12-03_rwfull'))
from data import CONFIG, NATIVE_IDS, sha, write
from pose import BASE, Pose

from egosmplx_pipeline.io import read


def main(training, output):
    manifest = ROOT / CONFIG['validation_manifest']
    assert sha(manifest) == CONFIG['validation_sha256']
    rows = read(manifest)['records']
    assert len(rows) == CONFIG['validation_images'] and all(r['split'] == 'validation' for r in rows)
    status = read(training / 'training.json')
    adapter = training / 'adapter_01.safetensors'
    assert status['state'] == 'completed'
    assert sha(adapter) == status['checkpoint_sha256']
    assert sha(BASE) == CONFIG['checkpoint_sha256']
    torch.set_num_threads(8)
    pose = Pose()
    pose.load_weights(adapter)
    pose.model.eval()
    observations = {}
    errors = []
    for i, row in enumerate(rows, 1):
        raw = (manifest.parent / row['image']).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row['image_sha256']
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        assert image is not None and list(image.shape[:2][::-1]) == row['size']
        xy = pose.predict(image)[NATIVE_IDS]
        target = np.asarray(row['keypoints308_xy'], dtype=np.float32)[NATIVE_IDS]
        mask = np.asarray(row['keypoints308_supervision_mask'], dtype=bool)[NATIVE_IDS]
        assert np.isfinite(xy).all()
        errors.extend(np.linalg.norm(xy[mask] - target[mask], axis=1).tolist())
        assert row['id'] not in observations
        observations[row['id']] = dict(image_sha256=row['image_sha256'], xy=xy.tolist())
        if not i % 50:
            print(f'RWfull validation detections {i}/{len(rows)}', flush=True)
    write(output / 'detections.json', dict(weights_sha256=status['checkpoint_sha256'],
          manifest_sha256=CONFIG['validation_sha256'], native_ids=NATIVE_IDS.tolist(),
          images=len(rows), valid_points=len(errors), mean_px=float(np.mean(errors)),
          pck20_percent=float(100 * np.mean(np.asarray(errors) <= 20)), observations=observations))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
