"""Recover independent 2D WiLoR palm observations in calibrated physical eye frames."""
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import torch

from egosmplx_pipeline import wilor_predict as wilor
from egosmplx_pipeline.io import read, sha, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
SOURCE = ROOT / 'outputs/robomocap_v10h_official22_full_20261209'
OUT = ROOT / 'outputs/robomocap_stereo_wrist_flow_20261210'
SIDES = ('left', 'right')
PALM = [0, 5, 9, 13, 17]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def calibration(cam):
    return np.array(cam['official_opencv_fisheye_K']), np.array(cam['official_opencv_fisheye_D'])


def perspective(photo, cam, k, size, rotation):
    yy, xx = np.indices(tuple(reversed(size)))
    ray = np.stack([xx, yy, np.ones_like(xx)], -1).reshape(-1, 3) @ np.linalg.inv(k).T @ rotation.T
    uv, _ = cv2.fisheye.projectPoints(ray.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), *calibration(cam))
    uv[ray[:, 2] <= 1e-8] = -1.
    return cv2.remap(photo, uv.reshape(*reversed(size), 2).astype('f'), None, cv2.INTER_LINEAR)


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    gated = load('gated_wilor', ROOT / 'runs/2026-11-29_video34_dv3_wrist_gated/predict_hands.py')
    gated.prior.perspective = perspective
    paths = read(ROOT / 'configs/pipeline.head01.developer.json')['paths']
    receipt_path = SOURCE / 'evidence/hands.json'
    receipt = read(receipt_path)
    assert receipt['exit_status'] == 0
    assert sha(Path(paths['wilor_checkpoint'])) == receipt['weights']['wilor']
    model, settings = wilor.load_wilor(paths['wilor_checkpoint'], paths['wilor_config'])
    model = model.cuda().eval()
    cameras = [read(SOURCE / f'camera_{side}.json') for side in SIDES]
    anchors = read(SOURCE / 'wrist_seeds.json')
    boxes = receipt['observations']
    wide = read(ROOT / 'runs/2026-11-27_vidihand2_wrist/evidence/video.json')
    data, jobs = {}, []
    for key, frame in boxes.items():
        best = {}
        for side in SIDES:
            hits = [max(((source != 'wide', a['confidence'], source, a['box'])
                         for source, entry in frame[eye].items() for a in entry['detections'] if a['side'] == side),
                        default=None) for eye in SIDES]
            if all(hits):
                best[side] = hits
        if not best:
            continue
        for j, eye in enumerate(SIDES):
            photo_path = SOURCE / 'images' / f'{key}_{eye}.png'
            photo = cv2.imread(str(photo_path))
            assert photo is not None
            options = {name: (im, k, r) for name, im, k, r in
                       gated.views(photo, cameras[j], wide['clip003_' + eye], anchors[key][eye])}
            for side, hits in best.items():
                _, confidence, source, bounds = hits[j]
                view, k, r = options[source]
                hand = wilor.ViTDetDataset(settings, view, np.array([bounds], dtype=np.float32),
                                          np.array([SIDES.index(side)]), rescale_factor=2.)[0]
                jobs.append((key, side, eye, confidence, source, hand, k, r))
    for start in range(0, len(jobs), 8):
        group = jobs[start:start + 8]
        batch = torch.utils.data.default_collate([j[5] for j in group])
        with torch.inference_mode():
            uv = model(wilor.recursive_to(batch, 'cuda'))['pred_keypoints_2d'].cpu().numpy()
        for (key, side, eye, confidence, source, hand, k, r), points in zip(group, uv):
            virtual = points[PALM] * hand['box_size'] * [-1 if side == 'left' else 1, 1] + hand['box_center']
            ray = np.column_stack((virtual, np.ones(len(PALM)))) @ np.linalg.inv(k).T @ r.T
            physical, _ = cv2.fisheye.projectPoints(ray.reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                                                     *calibration(cameras[SIDES.index(eye)]))
            assert np.isfinite(ray).all()
            data.setdefault(key, {}).setdefault(side, {})[eye] = dict(
                source=source, score=confidence, points=physical.reshape(-1, 2).tolist(), rays=ray.tolist())
    count = sum(len(v) for v in data.values())
    assert len(jobs) == 2 * count and count > 0
    write(OUT / 'observations.json', dict(receipt_sha256=sha(receipt_path),
          wilor_sha256=receipt['weights']['wilor'], joint_indices=PALM, count=count, data=data))
    print(f'Replayed both eyes for {count} matched frame-hands.', flush=True)


if __name__ == '__main__':
    main()
