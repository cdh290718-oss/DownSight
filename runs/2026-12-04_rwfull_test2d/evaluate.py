"""Evaluate four Sapiens checkpoints on the complete official RW test split."""
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
sys.path.insert(0, str(ROOT / 'runs/2026-12-03_rwfull'))
from data import CONFIG, JOINTS, NATIVE_IDS, Records, sha, write
from pose import BASE, Pose

SOURCE = ROOT / 'outputs/rwfull_20261203T055147Z'
OUT = ROOT / 'outputs/rwfull_test2d_20261204'
WEIGHTS = {
    'original': (BASE, CONFIG['checkpoint_sha256']),
    'rw5000': (ROOT / 'outputs/rw_a5000_training_20261117T122117126742Z/results/adapter_01.safetensors',
               '3879e3a8879128955d371844ba43e96ed643f1cb088fe7ce7df60aec6cc5bf66'),
    'rw20000': (ROOT / 'outputs/rw_a20000_training_20261117T152700444455Z/results/adapter_01.safetensors',
                CONFIG['rw20000_sha256']),
    'rwfull': (SOURCE / 'adapter_01.safetensors',
               'c90fc0e0beaa552e37d13d7e1ce0be66059c4fe704a2aed2735b24ebd77e7d8e'),
}


def metrics(values):
    values = values[np.isfinite(values)]
    return dict(points=int(values.size), rmse_px=float(np.sqrt(np.mean(values**2))),
                mean_px=float(np.mean(values)), pck20_percent=float(100*np.mean(values <= 20)))


def main():
    start = time.monotonic()
    torch.set_num_threads(8)
    records = Records('test')
    hashes = np.load(SOURCE / 'test_rgb_sha256.npy', allow_pickle=False)
    train = np.load(SOURCE / 'training_rgb_sha256.npy', allow_pickle=False)
    assert len(hashes) == 48024 and len(train) == 159410
    assert not np.intersect1d(hashes, train).size
    testdata = json.loads((SOURCE / 'test_data.json').read_text())
    assert testdata['decoded'] == 48024 and testdata['label_source_sha256'] == records.sha256
    model = Pose()
    subjects = np.array(records.subjects)
    summary = {}
    for name, (weights, expected) in WEIGHTS.items():
        assert sha(weights) == expected, name
        if name != 'original':
            model.load_weights(weights)
        model.model.eval()
        errors = np.full((len(records.keys), len(JOINTS)), np.nan, dtype=np.float64)
        for i in range(len(records.keys)):
            raw = (SOURCE / 'test_rgb' / f'{i:05d}.png').read_bytes()
            assert hashlib.sha256(raw).digest() == hashes[i].tobytes()
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            assert image is not None
            gt, valid = records.targets(i, image.shape[1], image.shape[0])
            pred = model.predict(image)[NATIVE_IDS][valid]
            error = np.linalg.norm(pred-gt[valid], axis=1)
            assert np.isfinite(error).all(), (name, i)
            errors[i, valid] = error
            if (i+1) % 100 == 0:
                progress = dict(state='running', model=name, images=i+1,
                                total=48024, elapsed_seconds=time.monotonic()-start)
                write(OUT / 'progress.json', progress)
                print(json.dumps(progress), flush=True)
            if (i+1) % 1000 == 0:
                np.save(OUT / (name + '_partial.npy'), errors, allow_pickle=False)
        np.save(OUT / (name + '_errors.npy'), errors, allow_pickle=False)
        summary[name] = dict(images=len(records.keys), failed_images=0, overall=metrics(errors),
                             per_subject={s:metrics(errors[subjects==s]) for s in sorted(set(subjects))},
                             per_joint={j['name']:metrics(errors[:,i]) for i,j in enumerate(JOINTS)},
                             checkpoint_sha256=expected)
        write(OUT / 'progress_summary.json', summary)
    result = dict(images=48024, pairs=24012, label_source_sha256=records.sha256,
                  image_digest_sha256=sha(SOURCE/'test_rgb_sha256.npy'),
                  cross_split_image_overlap=0, summary=summary,
                  elapsed_seconds=time.monotonic()-start,
                  metric='sqrt(mean((x-x_gt)^2+(y-y_gt)^2)); PCK Euclidean distance <=20 px')
    write(OUT/'summary.json', result)
    write(RUN/'evidence/results.json', result)
    write(OUT/'progress.json', dict(state='completed', elapsed_seconds=time.monotonic()-start))


if __name__ == '__main__':
    main()
