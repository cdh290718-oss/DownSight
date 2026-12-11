"""Run the selected 20K Sapiens2 checkpoint on the original stereo RGB window."""
import importlib.util
from pathlib import Path
import sys

import cv2
import numpy as np
from safetensors.torch import load_file
import torch

from egosmplx_pipeline.io import read, sha, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
SOURCE = ROOT / 'outputs/robomocap_v10h_official22_full_20261209'
TRAINED = ROOT / 'outputs/robomocap_sapiens2_22_20k_diverse_20261211'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(out):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    training = load('robo_sapiens_train', RUN.parent / '2026-12-10_robomocap_sapiens2_22_training/train.py')
    sys.path.insert(0, str(training.BASELINE))
    from pose import BASE, Pose

    report = read(TRAINED / 'training.json')
    result = read(TRAINED / 'test_rmse.json')
    checkpoint = TRAINED / report['best']['filename']
    digest = sha(checkpoint)
    assert result['best'] == report['best'] and report['exit_status'] == 0
    assert report['image_counts']['train'] == 20000 and result['best']['epoch'] == 5
    assert digest == result['best']['sha256'] and sha(BASE) == report['baseline_sha256']
    mapping = [row for row in read(TRAINED / 'joint_mapping.json')['mapping']
               if row['channel'] in report['supervised_channels']]
    assert {r['smplx_id'] for r in mapping} == set(range(22)) - {15}
    channels = [r['channel'] for r in mapping]

    pose = Pose()
    adapter = training.expand_head(pose)
    assert sha(adapter) == report['adapter_sha256']
    state = load_file(str(checkpoint))
    assert state.keys() == training.parameters_for_checkpoint(pose.model).keys()
    assert not pose.model.load_state_dict(state, strict=False).unexpected_keys
    del state
    pose.model.eval()
    tasks = [(row['pair'], eye) for row in read(SOURCE / 'window.json')['pairs'] for eye in ('left', 'right')]
    observations = {}
    for start in range(0, len(tasks), training.BATCH):
        batch = tasks[start:start + training.BATCH]
        samples, images = [], []
        for pair, side in batch:
            file = SOURCE / 'images' / f'{pair}_{side}.png'
            image = cv2.imread(str(file))
            assert image is not None
            samples.append(pose.prepare(image))
            images.append((sha(file), image.shape[:2][::-1]))
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            batch_inputs = torch.cat([sample['inputs'] for sample in samples])
            response = pose.model(batch_inputs)[:, channels].float().cpu().numpy()
        for (pair, eye), sample, heatmap, (file_hash, dimensions) in zip(batch, samples, response, images):
            coords, score = pose.codec.decode(heatmap)
            xy = training.inverse_udp(coords[0], sample['data_samples']['meta'])
            score = score.reshape(-1)
            assert np.isfinite(xy).all() and np.isfinite(score).all()
            inside = ((xy >= 0) & (xy < dimensions)).all(axis=1)
            observations.setdefault(pair, {})[eye] = dict(xy=xy.tolist(), score=score.tolist(),
                                                          in_frame=inside.tolist(), image_sha256=file_hash)
        if start % 32 == 0:
            print(f'Detected {start + len(batch)} of {len(tasks)} images', flush=True)
    write(out / 'detections.json', dict(model=result['best'], camera_images=len(tasks), mapping=mapping,
                                       observations=observations, flip_test=False,
                                       baseline_sha256=report['baseline_sha256'], adapter_sha256=report['adapter_sha256'],
                                       recorded_test=result['test']))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
