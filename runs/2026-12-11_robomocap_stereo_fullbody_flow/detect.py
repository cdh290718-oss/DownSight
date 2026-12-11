"""Cache a small set of paired 2D observations from real training images."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from egosmplx_pipeline.io import read, sha, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
ARCHIVE = ROOT / 'outputs/robomocap_sapiens2_22_training_20261210'
PREVIOUS = ROOT / 'outputs/robomocap_fullbody_flow_20261211'
BASE = ROOT / 'outputs/rw_a20000_training_20261117T152700444455Z/results/adapter_01.safetensors'
JOINTIDS = [16, 17, 18, 19, 21, 20, 1, 2, 4, 5, 7, 8]
CHANNELS = [5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14]
PICKS = 6
BATCH = 4


def predict(out):
    sys.path.insert(0, str(ROOT / 'runs/2026-12-03_rwfull'))
    from pose import Pose
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    pose = Pose()
    pose.load_weights(BASE)
    pose.model.eval()
    tasks = []
    for item in read(PREVIOUS / 'dataset.json')['sessions']:
        if item['split'] != 'train':
            continue
        session = item['session']
        packed = ARCHIVE / 'prepared_sessions' / session / 'samples.npz'
        if not packed.is_file():
            continue
        with np.load(packed, allow_pickle=False) as saved:
            images = saved['images']
            xy = saved['xy'][:, JOINTIDS]
            valid = saved['valid'][:, JOINTIDS]
        assert len(images) % 2 == 0
        ids = np.rint(np.linspace(0, len(images) // 2 - 1, PICKS)).astype(int)
        for p in ids:
            for i in (2 * p, 2 * p + 1):
                tasks.append((session, str(images[i]), xy[i], valid[i]))
    groups = {}
    for start in range(0, len(tasks), BATCH):
        jobs = tasks[start:start + BATCH]
        prepared = []
        for _, name, _, _ in jobs:
            image = cv2.imread(str(ARCHIVE / name))
            assert image is not None
            prepared.append(pose.prepare(image))
        inputs = torch.cat([sample['inputs'] for sample in prepared])
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            heat = pose.model(inputs)
            if pose.flip_test:
                heat = (heat + pose.model(inputs.flip(-1)).flip(-1)[:, pose.flip_indices]) / 2
            projections = heat[:, CHANNELS].float().cpu().numpy()
        for (session, name, official, valid), sample, heatmap in zip(jobs, prepared, projections):
            coords, score = pose.codec.decode(heatmap)
            meta = sample['data_samples']['meta']
            def pair(k):
                v = meta[k]
                return np.asarray(v.cpu() if torch.is_tensor(v) else v).reshape(2)
            point = coords.reshape(-1, 2) / pair('input_size') * pair('bbox_scale') + pair('bbox_center') - .5 * pair('bbox_scale')
            used = valid & np.isfinite(point).all(-1) & (score.reshape(-1) > .25)
            # Very far tracker failures are kept as missing input.
            used &= np.linalg.norm(point - official, axis=-1) < 65.
            point[~used] = 0.
            frame, eye = Path(name).stem.split('_')
            groups.setdefault(session, {}).setdefault(eye, {})[frame] = dict(
                xy=point.tolist(), valid=used.tolist(), distance_px=np.where(used,
                    np.linalg.norm(point - official, axis=-1), 0.).tolist())
        if start % 64 == 0:
            print(f'Processed {start + len(jobs)} of {len(tasks)} camera images.', flush=True)
    write(out / 'detections.json', dict(eye_images=len(tasks), checkpoint_sha256=sha(BASE), native_ids=JOINTIDS,
                                        split='train', sessions=groups, exit_status=0))
    print(f'Finished {len(tasks)} training camera images.', flush=True)


if __name__ == '__main__':
    predict(Path(sys.argv[1]))
