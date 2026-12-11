"""Train the Sapiens2 heatmap model and evaluate native-image pixel RMSE."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
import torch
from safetensors.torch import load_file, save_file

from egosmplx_pipeline.io import read, sha, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
BASELINE = ROOT / 'runs/2026-12-03_rwfull'
PREFLIGHT_RUN = ROOT / 'runs/2026-12-10_robomocap_sapiens2_22_preflight'
PREFLIGHT = ROOT / 'outputs/robomocap_sapiens2_22_preflight_20261210'
PREFLIGHT_IMAGES = ROOT / 'outputs/robomocap_10h_3s_20261208/images'
EXPECTED_IMAGES = dict(train=6000, val=1500, test=1500)
TOTAL_CHANNELS = 318
HEAD_LR = 1e-4
BACKBONE_LR = 1e-5
EPOCHS = 5
TRAINABLE_BLOCKS = 8
BATCH = 4
SEED = 20261210


def expand_head(pose):
    spec = importlib.util.spec_from_file_location('rw20000_318_preflight', PREFLIGHT_RUN / 'smoke.py')
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    pose.load_weights(check.RW20000)
    head = pose.model.decode_head
    head.conv_pose = check.expand(head.conv_pose)
    head.out_channels = TOTAL_CHANNELS
    return check.RW20000


def inverse_udp(coordinates, meta):
    def pair(name):
        value = meta[name]
        return np.asarray(value.cpu() if torch.is_tensor(value) else value, dtype=float).reshape(2)
    size, scale, center = (pair(name) for name in ('input_size', 'bbox_scale', 'bbox_center'))
    # UDP heatmap decoding returns coordinates normalized by the heatmap extent
    # and multiplied by the input size. Dividing here recovers that fraction.
    return np.asarray(coordinates, dtype=float) / size * scale + center - .5 * scale


class BatchSource:
    def __init__(self, pose, images, xy, valid, eyes, channels):
        self.pose, self.images, self.xy, self.valid, self.eyes = pose, images, xy, valid, eyes
        self.channels = channels
        assert xy.shape == (len(images), len(channels), 2)
        assert valid.shape == xy.shape[:2] and valid.any(axis=1).all()
        assert np.isfinite(xy[valid]).all()

    def inputs(self, records, training):
        view, targets, weights, source_visibility = [], [], [], []
        for index in records:
            image = cv2.imread(str(self.images[index]))
            if image is None:
                raise OSError(f'Unable to decode sample {index}')
            if training:
                xy = np.zeros((TOTAL_CHANNELS, 2), dtype=np.float32)
                mask = np.zeros(TOTAL_CHANNELS, dtype=np.float32)
                xy[self.channels] = self.xy[index]
                mask[self.channels] = self.valid[index]
                result = self.pose.prepare(image, xy, mask)
                data = result['data_samples']
                targets.append(torch.as_tensor(data['heatmaps'], device='cuda', dtype=torch.float32))
                weights.append(torch.as_tensor(data['keypoint_weights'], device='cuda',
                                               dtype=torch.float32).reshape(TOTAL_CHANNELS))
            else:
                result = self.pose.prepare(image)
                source_visibility.append(result['data_samples']['meta'])
            view.append(result['inputs'])
        if training:
            return torch.cat(view), torch.stack(targets), torch.stack(weights)
        return torch.cat(view), source_visibility


def read_sets(out, pose, channels, smoke, train_images=EXPECTED_IMAGES['train']):
    if smoke:
        with np.load(PREFLIGHT / 'targets.npz', allow_pickle=False) as data:
            names = [f'{pair}_{eye}.png' for pair in data['pairs'][:4] for eye in ('left', 'right')]
            xy, valid = (data[k][:4].reshape(-1, TOTAL_CHANNELS, *data[k].shape[3:])[:, channels]
                         for k in ('xy', 'mask'))
        samples = BatchSource(pose, [PREFLIGHT_IMAGES / n for n in names],
                              xy, valid, np.tile(['left', 'right'], 4), channels)
        return dict(train=samples, val=samples, test=samples), sha(PREFLIGHT / 'targets.npz')
    path = out / 'samples.npz'
    proof = read(out / 'preparation.json')
    checksum = sha(path)
    assert checksum == proof['dataset_sha256'] and proof['exit_status'] == 0
    sets, people = {}, []
    with np.load(path, allow_pickle=False) as data:
        assert len(np.unique(data['images'])) == len(data['images'])
        for key, count in {**EXPECTED_IMAGES, 'train': train_images}.items():
            selected = data['split'] == key
            assert int(selected.sum()) == count
            people.append(set(data['participant'][selected]))
            images = [(out / name).resolve() for name in data['images'][selected]]
            for item in images:
                item.relative_to((out / 'rgb').resolve())
            sets[key] = BatchSource(pose, images, data['xy'][selected], data['valid'][selected],
                                    data['eye'][selected], channels)
    assert sum(map(len, people)) == len(set.union(*people))
    return sets, checksum


def rmse(squared, valid, mapping, eyes):
    def metric(mask):
        n = int(mask.sum())
        return dict(valid_points=n, rmse_px=float(math.sqrt(squared[mask].mean())) if n else None)

    assert valid.any() and np.isfinite(squared[valid]).all()
    per_joint = {joint['name']: metric(valid & (np.arange(len(mapping))[None, :] == i))
                 for i, joint in enumerate(mapping)}
    old = np.asarray([j['channel'] < 308 for j in mapping])[None]
    return dict(total=metric(valid), original12=metric(valid & old), added10=metric(valid & ~old),
                eyes={side: metric(valid & (eyes[:, None] == side)) for side in ('left', 'right')},
                joints=per_joint)


@torch.no_grad()
def evaluate(pose, samples, mapping):
    pose.model.eval()
    errors = []
    for start in range(0, len(samples.images), BATCH):
        ids = slice(start, start + BATCH)
        inputs, metas = samples.inputs(range(start, min(start + BATCH, len(samples.images))), False)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            response = pose.model(inputs)[:, samples.channels].float().cpu().numpy()
        coordinates = np.stack([inverse_udp(pose.codec.decode(hm)[0][0], m) for hm, m in zip(response, metas)])
        truth = samples.xy[ids]
        errors.append(np.sum((coordinates - truth)**2, axis=-1))
    return rmse(np.concatenate(errors), samples.valid, mapping, samples.eyes)


def train_epoch(pose, samples, optimizer, epoch, steps, rng, inactive, out, smoke):
    model = pose.model
    model.train()
    model.backbone.eval()
    if epoch > 1:
        for block in model.backbone.blocks[-TRAINABLE_BLOCKS:]:
            block.train()
    final = model.decode_head.conv_pose
    frozen_weight = final.weight[inactive].detach().clone()
    frozen_bias = final.bias[inactive].detach().clone()
    losses = []
    start = time.monotonic()
    order = rng.permutation(len(samples.images))
    for i in range(steps):
        ids = order[i * BATCH:(i + 1) * BATCH]
        inputs, target, weights = samples.inputs(ids, True)
        weight = weights[..., None, None]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            estimated = model(inputs)
        assert estimated.shape == target.shape and float(weights.sum()) > 0
        loss = ((estimated.float() - target).square() * weight).sum() / (
            weights.sum() * target.shape[-1] * target.shape[-2])
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.,
                                      error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            final.weight[inactive] = frozen_weight
            final.bias[inactive] = frozen_bias
        losses.append(float(loss.detach()))
        if (i + 1) % 50 == 0 or i + 1 == steps:
            progress = dict(phase='training_smoke' if smoke else 'training',
                            epoch=epoch, step=i + 1, steps=steps, mean_loss=float(np.mean(losses)),
                            elapsed_s=time.monotonic() - start,
                            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated())
            write(out / 'status.json', progress)
            print(json.dumps(progress), flush=True)
    return float(np.mean(losses))


def parameters_for_checkpoint(model):
    return {key: value.cpu().contiguous() for key, value in model.state_dict().items()
            if key.startswith('decode_head.') or
            (key.startswith('backbone.blocks.') and int(key.split('.')[2]) >= len(model.backbone.blocks) - TRAINABLE_BLOCKS)}


def enable_tail(optimizer, model):
    tail = torch.nn.ModuleList(list(model.backbone.blocks[-TRAINABLE_BLOCKS:]))
    tail.requires_grad_(True)
    optimizer.add_param_group(dict(params=list(tail.parameters()), lr=BACKBONE_LR))


def save_resume(path, model, optimizer, rng, epoch, data_hash, validation, best):
    temporary = path.with_suffix('.pending')
    with temporary.open('wb') as fd:
        torch.save(dict(epoch=epoch, model=parameters_for_checkpoint(model),
                        optimizer=optimizer.state_dict(), rng=rng.bit_generator.state,
                        torch_rng=torch.random.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                        data_hash=data_hash, validation=validation, best=best), fd)
    temporary.replace(path)


def main(out, smoke, train_images=EXPECTED_IMAGES['train']):
    assert torch.cuda.is_available()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    sys.path.insert(0, str(BASELINE))
    from pose import BASE, Pose

    mapping = read(out / 'joint_mapping.json')['mapping']
    channels = np.asarray([x['channel'] for x in mapping])
    assert len(set(channels)) == 22 and 317 in channels
    pose = Pose()
    adapter = expand_head(pose)
    model = pose.model
    assert len(model.backbone.blocks) == 40
    model.requires_grad_(False)
    model.decode_head.requires_grad_(True)
    sets, data_hash = read_sets(out, pose, channels, smoke, train_images)
    train = sets['train']
    supervised = np.zeros(TOTAL_CHANNELS, dtype=bool)
    supervised[channels] = train.valid.any(axis=0)
    inactive = torch.from_numpy(~supervised).to('cuda')
    head_group = dict(params=list(model.decode_head.parameters()), lr=HEAD_LR)
    optimizer = torch.optim.AdamW([head_group], weight_decay=.01)
    rng = np.random.default_rng(SEED)
    epochs = 2 if smoke else EPOCHS
    steps = 1 if smoke else math.ceil(len(train.images) / BATCH)
    latest = out / 'last_training.pt'
    completed = 0
    validation, best = [], None
    if not smoke and latest.is_file():
        saved = torch.load(latest, map_location='cpu', weights_only=False)
        assert saved['data_hash'] == data_hash
        assert not model.load_state_dict(saved['model'], strict=False).unexpected_keys
        completed, validation, best = saved['epoch'], saved['validation'], saved['best']
        if completed >= 2:
            enable_tail(optimizer, model)
        optimizer.load_state_dict(saved['optimizer'])
        rng.bit_generator.state = saved['rng']
        torch.random.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state(saved['cuda_rng'])
        del saved
    for epoch in range(completed + 1, epochs + 1):
        if epoch == 2:
            enable_tail(optimizer, model)
        write(out / 'status.json', dict(phase='training_smoke' if smoke else 'training',
                                       epoch=epoch, step=0, steps=steps))
        loss = train_epoch(pose, train, optimizer, epoch, steps, rng, inactive, out, smoke)
        write(out / 'status.json', dict(phase='validation', epoch=epoch))
        val = evaluate(pose, sets['val'], mapping)
        result = dict(epoch=epoch, mean_train_loss=loss, backbone_blocks_trainable=0 if epoch == 1 else TRAINABLE_BLOCKS,
                      validation=val)
        validation.append(result)
        write(out / f'validation_{epoch:02d}.json', result)
        metric = val['total']['rmse_px']
        if not smoke and (best is None or metric < best['validation_rmse_px']):
            path = out / f'best_after_epoch_{epoch:02d}.safetensors'
            save_file(parameters_for_checkpoint(model), str(path))
            best = dict(epoch=epoch, validation_rmse_px=metric, filename=path.name, sha256=sha(path))
            write(out / 'best.json', best)
        if not smoke:
            save_resume(latest, model, optimizer, rng, epoch, data_hash, validation, best)
        print(f'Epoch {epoch}: validation RMSE {metric:.4f} px', flush=True)
    test_result = None
    if not smoke:
        path = out / best['filename']
        assert sha(path) == best['sha256']
        state = load_file(str(path))
        assert set(state) == set(parameters_for_checkpoint(model))
        assert not model.load_state_dict(state, strict=False).unexpected_keys
        write(out / 'status.json', dict(phase='test', best_epoch=best['epoch']))
        test_result = evaluate(pose, sets['test'], mapping)
        write(out / 'test_rmse.json', dict(best=best, test=test_result))
    report = dict(exit_status=0, source='engineering_smoke_same_local_samples' if smoke else 'official_participant_split',
                  dataset_sha256=data_hash, baseline_sha256=sha(BASE), adapter_sha256=sha(adapter),
                  script_sha256=sha(Path(__file__)),
                  execution_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  worktree_dirty=bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT)),
                  image_counts={k: len(v.images) for k, v in sets.items()}, batch=BATCH, seed=SEED,
                  head_lr=HEAD_LR, tail_lr=BACKBONE_LR, supervised_channels=np.flatnonzero(supervised).tolist(),
                  head_train_valid_images=int(train.valid[:, np.flatnonzero(channels == 317)[0]].sum()),
                  validation=validation, best=best, test=test_result)
    write(out / ('smoke.json' if smoke else 'training.json'), report)
    write(out / 'status.json', dict(phase='smoke_completed' if smoke else 'completed', result=best))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('stage', choices=('train', 'smoke'))
    parser.add_argument('--train-images', type=int, default=EXPECTED_IMAGES['train'])
    args = parser.parse_args()
    if args.train_images <= 0 or args.train_images % BATCH:
        parser.error('--train-images must be a positive multiple of the batch size')
    args.out.resolve().relative_to(ROOT / 'outputs')
    main(args.out.resolve(), args.stage == 'smoke', args.train_images)
