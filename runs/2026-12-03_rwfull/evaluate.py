"""Evaluate the fixed RWfull epoch-1 and RW20000 weights on identical full test RGB."""
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from data import CONFIG, JOINTS, NATIVE_IDS, ROOT, Records, sha, write
from pose import BASE, Pose

RW20000 = (ROOT / 'outputs/rw_a20000_training_20261117T152700444455Z'
           / 'results/adapter_01.safetensors')


def score(errors):
    errors = errors[np.isfinite(errors)]
    return dict(points=int(errors.size), mean_px=float(errors.mean()) if errors.size else None,
                pck20_percent=float(100 * (errors <= 20).mean()) if errors.size else None)


def main(out):
    start = time.monotonic()
    records = Records('test')
    train_hashes = np.load(out / 'training_rgb_sha256.npy', allow_pickle=False)
    test_hashes = np.load(out / 'test_rgb_sha256.npy', allow_pickle=False)
    assert len(train_hashes) == CONFIG['train_images']
    assert len(test_hashes) == len(records.keys)
    assert not np.intersect1d(train_hashes, test_hashes).size
    rwfull = out / 'adapter_01.safetensors'
    checkpoint_hashes = dict(original=sha(BASE), rw20000=sha(RW20000), rwfull=sha(rwfull))
    assert checkpoint_hashes['original'] == CONFIG['checkpoint_sha256']
    assert checkpoint_hashes['rw20000'] == CONFIG['rw20000_sha256']
    training = json.loads((out / 'training.json').read_text())
    test_data = json.loads((out / 'test_data.json').read_text())
    assert training['state'] == 'completed' and training['checkpoint_sha256'] == checkpoint_hashes['rwfull']
    assert test_data['label_source_sha256'] == records.sha256

    pose = Pose()
    subjects = np.array(records.subjects)
    summary = {}
    for name, adapter in [('rw20000', RW20000), ('rwfull', rwfull)]:
        pose.load_weights(adapter)
        pose.model.eval()
        errors = np.full((len(records.keys), len(JOINTS)), np.nan, dtype=np.float64)
        for i in range(len(records.keys)):
            raw = (out / 'test_rgb' / f'{i:05d}.png').read_bytes()
            assert hashlib.sha256(raw).digest() == test_hashes[i].tobytes()
            im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            xy, valid = records.targets(i, im.shape[1], im.shape[0])
            diff = np.linalg.norm(pose.predict(im)[NATIVE_IDS][valid] - xy[valid], axis=1)
            assert np.isfinite(diff).all(), (name, i)
            errors[i, valid] = diff
            if (i + 1) % 500 == 0:
                progress = dict(model=name, images=i+1, total=len(records.keys),
                                elapsed_seconds=time.monotonic()-start)
                write(out / 'test_progress.json', progress)
                print(progress, flush=True)
        np.save(out / f'{name}_test_errors.npy', errors, allow_pickle=False)
        summary[name] = dict(overall=score(errors), per_subject={
            s: score(errors[subjects == s]) for s in sorted(set(subjects))}, per_joint={
            joint['name']: score(errors[:, j]) for j, joint in enumerate(JOINTS)})
    write(out / 'test_summary.json', dict(images=len(records.keys), checkpoint_sha256=checkpoint_hashes,
          label_source_sha256=records.sha256, test_rgb_digest_sha256=sha(out / 'test_rgb_sha256.npy'),
          cross_split_image_overlap=0, summary=summary, elapsed_seconds=time.monotonic()-start))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
