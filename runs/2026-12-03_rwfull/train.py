"""Run the fixed one-epoch RWfull protocol using the historical RW optimizer."""
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import save_file

from data import CONFIG, NATIVE_IDS, ROOT, Records, TrainingRGB, official_splits, sha, write
from pose import BASE, REPO, Pose


def validate(pose, manifest):
    pose.model.eval()
    distances = []
    parent = (ROOT / CONFIG['validation_manifest']).parent
    for row in manifest:
        path = parent / row['image']
        assert sha(path) == row['image_sha256']
        im = cv2.imread(str(path))
        assert im is not None and list(im.shape[:2][::-1]) == row['size']
        mask = np.asarray(row['keypoints308_supervision_mask'], bool)
        error = np.linalg.norm(pose.predict(im)[mask] - np.asarray(row['keypoints308_xy'])[mask], axis=1)
        assert np.isfinite(error).all()
        distances.extend(error.tolist())
    assert distances
    return dict(images=len(manifest), points=len(distances), mean_px=float(np.mean(distances)),
                pck20_percent=float(100 * np.mean(np.asarray(distances) <= 20)))


def main(out):
    start = time.monotonic()
    c = CONFIG
    assert c['epochs'] == 1 and c['batch_size'] == 1 and c['precision'] == 'bf16'
    torch.set_num_threads(8)
    random.seed(c['seed'])
    np.random.seed(c['seed'])
    torch.manual_seed(c['seed'])
    records = Records('train')
    test = Records('test')
    valid_path = ROOT / c['validation_manifest']
    assert sha(valid_path) == c['validation_sha256']
    validation = json.loads(valid_path.read_text())['records']
    assert len(validation) == c['validation_images']
    official_validation = official_splits()['validation']
    assert all(r['split'] == 'validation' and r['sequence'] in official_validation for r in validation)
    validation_hashes = {bytes.fromhex(r['image_sha256']) for r in validation}
    assert subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'],
                                   text=True).strip() == c['sapiens_commit']
    assert sha(BASE) == c['checkpoint_sha256']

    rgb = TrainingRGB(records.keys)
    write(out / 'inputs.json', dict(train=records.summary(), test=test.summary(),
                                    validation_images=len(validation), validation_sha256=sha(valid_path),
                                    source_commit=c['sapiens_commit'], original_weight_sha256=c['checkpoint_sha256'],
                                    cross_split_sequence_overlap=0, init_wall_seconds=time.monotonic()-start))
    pose = Pose()
    model = pose.model
    assert len(model.backbone.blocks) == 40
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    leaves = dict(model.named_parameters())
    groups = [dict(params=[p for n, p in leaves.items() if n.startswith(prefix)], lr=c[rate])
              for prefix, rate in [('decode_head.', 'head_lr'), ('backbone.', 'backbone_lr')]]
    assert sum(len(g['params']) for g in groups) == len(leaves)
    optimizer = torch.optim.AdamW(groups, weight_decay=c['weight_decay'])
    batch = c['gradient_accumulation']
    total = math.ceil(len(records.keys) / batch)
    warmup = c['warmup_steps']
    def multiplier(step):
        return min(1., (step+1)/warmup) * max(0., (total-step) / max(1, total-warmup))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)

    torch.cuda.reset_peak_memory_stats()
    model.train()
    order = list(range(len(records.keys)))
    random.shuffle(order)
    hashes = np.empty(len(order), dtype='V32')
    optimizer.zero_grad(set_to_none=True)
    for offset, i in enumerate(order):
        image, digest = rgb.read(i)
        if digest in validation_hashes:
            raise ValueError(f'Validation RGB duplicated in training at index {i}')
        hashes[i] = np.void(digest)
        joint_xy, valid = records.targets(i, image.shape[1], image.shape[0])
        if not valid.any():
            raise ValueError(f'No supervised joints at training index {i}')
        points = np.zeros((308, 2), np.float32)
        mask = np.zeros(308, np.float32)
        points[NATIVE_IDS], mask[NATIVE_IDS] = joint_xy, valid
        d = pose.prepare(image, points, mask)
        ds = d['data_samples']
        target = torch.as_tensor(ds['heatmaps'], device=d['inputs'].device, dtype=torch.float32)[None]
        weight = torch.as_tensor(ds['keypoint_weights'], device=d['inputs'].device, dtype=torch.float32).reshape(1, 308, 1, 1)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            heatmaps = model(d['inputs'])
        loss = ((heatmaps.float()-target).square()*weight).sum() / (weight.sum()*target.shape[-2]*target.shape[-1]).clamp_min(1.)
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite loss at training index {i}')
        (loss / min(batch, len(order) - (offset // batch) * batch)).backward()
        if (offset + 1) % batch and offset + 1 != len(order):
            continue
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), c['clip_grad_norm'], error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step = math.ceil((offset + 1) / batch)
        if step == 1 or step % 10 == 0 or step == total:
            result = dict(state='training', step=step, total_steps=total, images_seen=offset+1,
                          loss=float(loss.detach()), gradient_norm=float(gradient),
                          elapsed_seconds=time.monotonic()-start, peak_gpu_bytes=torch.cuda.max_memory_allocated())
            write(out / 'training.json', result)
            print(result, flush=True)

    after = validate(pose, validation)
    write(out / 'validation_after.json', after)
    checkpoint = {n: p.detach().cpu().contiguous() for n, p in leaves.items()}
    checkpoint.update({n: b.detach().cpu().contiguous() for n, b in model.named_buffers()
                       if n.startswith('decode_head.')})
    path = out / 'adapter_01.safetensors'
    staging = path.with_suffix('.tmp')
    save_file(checkpoint, str(staging))
    staging.replace(path)
    np.save(out / 'training_rgb_sha256.npy', hashes, allow_pickle=False)
    write(out / 'training.json', dict(state='completed', step=total, total_steps=total,
                                      images_seen=len(order), checkpoint_sha256=sha(path),
                                      elapsed_seconds=time.monotonic()-start))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
