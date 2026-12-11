"""Train two matched full-body flows differing only in the reprojection loss."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from egosmplx_pipeline.io import read, sha, write
from data import EXTRA, PREVIOUS, prepare, prior
from train import atomic_checkpoint, load_rest, residual_metrics


EPOCHS = 10
GEOMETRY_WEIGHT = .075
PIXEL_SCALE = 8.


class StereoVelocity(prior.Velocity):
    def __init__(self, initial=None):
        super().__init__()
        if initial is not None:
            self.load_state_dict(initial)
        old = self.entry
        self.entry = nn.Conv1d(old.in_channels + EXTRA, old.out_channels, 1)
        with torch.no_grad():
            self.entry.bias.copy_(old.bias)
            self.entry.weight.zero_()
            self.entry.weight[:, :(old.in_channels - 3)] = old.weight[:, :-3]
            self.entry.weight[:, -3:] = old.weight[:, -3:]


def rotation(vectors):
    x, y, z = vectors.unbind(-1)
    o = torch.zeros_like(x)
    k = torch.stack((o, -z, y, z, o, -x, -y, x, o), dim=-1).reshape(*x.shape, 3, 3)
    theta = vectors.norm(dim=-1)
    a = torch.sinc(theta / torch.pi)[..., None, None]
    b = .5 * torch.sinc(theta / (2 * torch.pi)).square()[..., None, None]
    return torch.eye(3, device=x.device, dtype=x.dtype) + a * k + b * (k @ k)


def base_rot(context):
    ab = context[..., :prior.ROTATIONS * 6].reshape(*context.shape[:2], prior.ROTATIONS, 3, 2)
    a = F.normalize(ab[..., 0], dim=-1)
    z = F.normalize(torch.cross(a, ab[..., 1], dim=-1), dim=-1)
    return torch.stack((a, torch.cross(z, a, dim=-1), z), dim=-1)


class Projector:
    def __init__(self):
        _, parents = load_rest()
        depth = [0]
        for parent in parents[1:]:
            depth.append(depth[parent] + 1)
        done = [0]
        self.groups = []
        for level in range(1, max(depth) + 1):
            group = [j for j, d in enumerate(depth) if d == level]
            upstream = [parents[j] for j in group]
            self.groups.append((group, upstream, [done.index(p) for p in upstream]))
            done.extend(group)
        self.reorder = np.argsort(done).tolist()
        self.translation_first = prior.ROTATIONS * 6

    def fk(self, x, endpoint, rest):
        local = base_rot(x) @ rotation(endpoint[..., :-1, :])
        # The two wrist joints are leaves, so their rotation cannot affect the
        # 22 supervised centers. Keep identity placeholders in the FK stack.
        leaves = torch.eye(3, device=x.device).expand(*local.shape[:2], 2, 3, 3)
        local = torch.cat((local, leaves), dim=2)
        torso = (x[..., self.translation_first:self.translation_first + 3] + endpoint[..., -1, :]) * prior.METRES_PER_UNIT
        position, world = torso[:, :, None], local[:, :, :1]
        for ids, parents, slots in self.groups:
            rotations = world[:, :, slots]
            offset = rest[:, ids] - rest[:, parents]
            children = position[:, :, slots] + (rotations @ offset[:, None, :, :, None])[..., 0]
            position = torch.cat((position, children), dim=2)
            world = torch.cat((world, rotations @ local[:, :, ids]), dim=2)
        return position[:, :, self.reorder]

    def pixels(self, x, endpoint, data):
        positions = self.fk(x, endpoint, data['rest'])
        cam = (positions[:, :, None] - data['cam_pos'][..., None, :]) @ data['cam_rot']
        xy = cam[..., :2]
        r = xy.norm(dim=-1).clamp_min(1e-7)
        z = cam[..., 2]
        theta = torch.atan2(r, z.clamp_min(1e-5))
        theta2 = theta.square()
        d = data['dist'][:, None, :, None]
        radius = theta * (1 + theta2 * (d[..., 0] + theta2 * (d[..., 1] + theta2 * (d[..., 2] + theta2 * d[..., 3]))))
        intr = data['intr'][:, None, :, None, :]
        return (xy * (radius / r)[..., None]) * intr[..., :2] + intr[..., 2:], z

    def loss(self, x, endpoint, batch):
        xy, z = self.pixels(x, endpoint, batch)
        error = ((xy - batch['loss_xy']) / PIXEL_SCALE).square().sum(-1)
        robust = (1. + error).sqrt() - 1.
        front = 8. * F.relu(.08 - z)
        w = batch['loss_weight']
        return ((robust + front) * w).sum() / w.sum().clamp_min(1.)


def tensors(out):
    keys = ('extra', 'cam_rot', 'cam_pos', 'intr', 'dist', 'rest', 'loss_xy', 'loss_weight', 'ideal', 'visible')
    with np.load(PREVIOUS / 'windows.npz', allow_pickle=False) as src, np.load(
            out / 'stereo_windows.npz', allow_pickle=False) as stereo:
        return {split: {key: torch.from_numpy(items[split + '_' + key])
                        for items, group in ((src, ('context', 'target', 'mask')), (stereo, keys)) for key in group}
                for split in ('train', 'val', 'test')}


@torch.no_grad()
def metrics(projector, record, prediction, device):
    numbers = residual_metrics(prediction, record['target'].numpy(), record['mask'].numpy())
    sums = torch.zeros(3, dtype=torch.float64)
    weights = torch.zeros(3, dtype=torch.float64)
    groups = (list(range(22)), [13, 14, 16, 17, 18, 19], [18, 19])
    keys = ('cam_rot', 'cam_pos', 'intr', 'dist', 'rest')
    for apply in torch.arange(len(prediction)).split(prior.BATCH):
        x = record['context'][apply].to(device)
        pred = torch.from_numpy(prediction[apply]).to(device)
        data = {k: record[k][apply].to(device) for k in keys}
        uv, _ = projector.pixels(x, pred, data)
        target = record['ideal'][apply].to(device)
        valid = record['visible'][apply].to(device)
        values = (uv - target).square().sum(-1)
        for i, ids in enumerate(groups):
            sums[i] += (values[..., ids] * valid[..., ids]).sum().double().cpu()
            weights[i] += valid[..., ids].sum().double().cpu()
    numbers.update(dict(zip(('stereo_rmse_px', 'stereo_shoulder_elbow_rmse_px', 'stereo_elbow_rmse_px'),
                            (sums / weights.clamp_min(1.)).sqrt().tolist())))
    return numbers


def training(out, epochs, device):
    torch.set_num_threads(4)
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.14)
    datasets = tensors(out)
    train, valid = datasets['train'], datasets['val']
    projector = Projector()
    predecessor = PREVIOUS / 'fullbody_flow.pt'
    previous = read(PREVIOUS / 'training.json')
    assert sha(predecessor) == previous['checkpoint_sha256']
    initialization = torch.load(predecessor, weights_only=True, map_location='cpu')['state_dict']
    checkpoint_outputs, history, result = {}, {}, {}
    for name, geo in (('stereo_condition', 0.), ('stereo_reprojection', GEOMETRY_WEIGHT)):
        torch.manual_seed(prior.SEED)
        shuffle = torch.Generator().manual_seed(prior.SEED)
        model = StereoVelocity(initialization).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.00024, weight_decay=.01)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00006)
        best, history[name] = float('inf'), []
        target_path = out / f'{name}.pt'
        x_val = torch.cat((valid['context'], valid['extra']), dim=-1)
        for epoch in range(epochs):
            model.train()
            loss_total = torch.zeros(2, device=device)
            batches = torch.randperm(len(train['context']), generator=shuffle).split(prior.BATCH)
            for ids in batches:
                x = train['context'][ids].to(device)
                cond = torch.cat((x, train['extra'][ids].to(device)), dim=-1)
                clean, mask = train['target'][ids].to(device), train['mask'][ids, ..., None].to(device)
                noise = torch.randn_like(clean) * prior.SIGMA * mask
                tau = torch.rand(len(ids), device=device)
                t = tau[..., None, None, None]
                state = torch.lerp(noise, clean, t)
                v = model(state, tau, cond)
                vf = ((v - (clean - noise)).square() * mask).sum() / (3 * mask.sum())
                reproject = vf.new_zeros(())
                if geo:
                    endpoint = (state + (1. - t) * v) * mask
                    data = {k: train[k][ids].to(device) for k in (
                        'cam_rot', 'cam_pos', 'intr', 'dist', 'rest', 'loss_xy', 'loss_weight')}
                    reproject = projector.loss(x, endpoint, data)
                loss = vf + geo * min(1., (epoch + 1)/3.) * reproject
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5, error_if_nonfinite=True)
                optimizer.step()
                loss_total += torch.stack((vf.detach(), reproject.detach()))
            schedule.step()
            estimate = prior.sample(model, x_val, valid['mask'], device)
            score = metrics(projector, valid, estimate, device)
            rating = score['body_rotation_mae_deg'] + .1 * score['pelvis_error_mm'] + .12 * score['stereo_rmse_px']
            row = dict(epoch=epoch + 1, selection_score=rating,
                       flow_mse=float(loss_total[0] / len(batches)),
                       reprojection_loss=float(loss_total[1] / len(batches)), **score)
            if rating < best:
                best = rating
                atomic_checkpoint(target_path, dict(state_dict=model.state_dict(), epoch=epoch + 1,
                                                   score=rating, stereo_context=EXTRA, reprojection_weight=geo))
            history[name].append(row)
            write(out / 'progress.json', dict(method=name, epochs=epochs, history=history))
            print(name, row, flush=True)
        picked = torch.load(target_path, weights_only=True, map_location=device)
        model.load_state_dict(picked['state_dict'])
        result[name] = {}
        for split in ('val', 'test'):
            record = datasets[split]
            context = torch.cat((record['context'], record['extra']), dim=-1)
            pred = prior.sample(model, context, record['mask'], device)
            result[name][split] = metrics(projector, record, pred, device)
        checkpoint_outputs[name] = dict(epoch=picked['epoch'], weight_sha256=sha(target_path),
                                        reprojection_weight=geo, parameters=sum(v.numel() for v in model.parameters()))
    baseline = prior.Velocity().to(device)
    baseline.load_state_dict(initialization)
    result['previous'] = {}
    for split in ('val', 'test'):
        record = datasets[split]
        pred = prior.sample(baseline, record['context'], record['mask'], device)
        result['previous'][split] = metrics(projector, record, pred, device)
    write(out / 'training.json', dict(exit_status=0, device=str(device), epochs=epochs,
          initialized_from_sha256=sha(predecessor), dataset_sha256=sha(out / 'dataset.json'),
          trained=checkpoint_outputs, history=history, scores=result))
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if not (args.out / 'dataset.json').is_file():
        prepare(args.out, args.out / 'detections.json')
    if not args.prepare_only:
        training(args.out, args.epochs, torch.device(args.device))
