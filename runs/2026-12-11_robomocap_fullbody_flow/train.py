"""Train on official cached RoboMoCap sessions and audit held-out participants."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from egosmplx_pipeline.io import read, sha, write
import model as flow


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
ARCHIVE = ROOT / 'outputs/robomocap_sapiens2_22_training_20261210'
TARGET = ROOT / 'outputs/robomocap_wrist_convention_check_20261209/input/meta.json'
WEIGHTS = ROOT.parent / 'EgoSMPLX/common/utils/human_model_files/smplx/SMPLX_NEUTRAL.npz'


def load_rest():
    with np.load(WEIGHTS, allow_pickle=False) as saved:
        rest = (saved['J_regressor'] @ saved['v_template'])[:22]
        parents = saved['kintree_table'][0, :22].astype(int)
    assert parents[-4:].tolist() == [16, 17, 18, 19]
    return rest, parents


def windows(out):
    plan = read(ARCHIVE / 'acquisition_plan.json')
    held_out = read(TARGET)['participant']
    rng = np.random.default_rng(flow.SEED)
    rest, parents = load_rest()
    collected = {name: [] for name in ('train', 'val', 'test')}
    records, skipped = [], []
    split_subjects = {k: set() for k in collected}
    train_stride, held_stride = 12, 24
    target_action = 'actions/dynamic_recovery/DR03/session_007'
    for row in plan['sessions']:
        name, split = row['path'], row['split']
        path = ARCHIVE / 'data' / name / 'motions/smplx.npz'
        meta = read(path.parent.parent / 'meta.json')
        if meta['participant'] == held_out or name == target_action:
            skipped.append(dict(session=name, participant_code=row['participant']))
            continue
        split_subjects[split].add(row['participant'])
        motion_hash = sha(path)
        expected = next(a['sha256'] for a in row['assets'] if a['path'].endswith('/smplx.npz'))
        assert motion_hash == expected and 'Z-up metres' in meta['smplx']['frame']
        with np.load(path, allow_pickle=False) as d:
            t, valid = d['t'][::4], d['valid'][::4]
            rotation = np.concatenate((d['global_orient'][::4, None], d['body_pose'][::4, :19]), axis=1)
            pelvis = d['pelvis'][::4]
        assert rotation.shape[1:] == (flow.ROTATIONS, 3)
        valid &= np.isfinite(rotation).all((1, 2)) & np.isfinite(pelvis).all(1)
        consecutive = (np.abs(np.diff(t) - 1/30) < .004) & valid[:-1] & valid[1:]
        count = np.convolve(consecutive, np.ones(flow.WINDOW - 1, dtype=int), mode='valid')
        stride = train_stride if split == 'train' else held_stride
        starts = np.flatnonzero(count == flow.WINDOW - 1)[::stride]
        for i in starts:
            end = i + flow.WINDOW
            collected[split].append(flow.dataset_example(rotation[i:end], pelvis[i:end], rest, parents, rng))
        records.append(dict(session=name, participant_code=row['participant'], split=split,
                            motion_sha256=motion_hash, windows=len(starts), sample_stride=stride))
    assert all(split_subjects.values()) and not any(split_subjects[a] & split_subjects[b]
        for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')))
    assert skipped and all(collected.values())
    arrays = {f'{split}_{feature}': np.stack(data) for split, seq in collected.items()
              for feature, data in zip(('context', 'target', 'mask'), zip(*seq))}
    path = out / 'windows.npz'
    np.savez(path, **arrays)
    record = dict(exit_status=0, source_revision=plan['revision'], neutral_sha256=sha(WEIGHTS),
                  acquisition_sha256=sha(ARCHIVE / 'acquisition_plan.json'), windows_sha256=sha(path),
                  target_excluded=target_action, excluded_sessions=skipped,
                  participants={k: sorted(v) for k, v in split_subjects.items()},
                  windows={k: len(v) for k, v in collected.items()}, sessions=records)
    write(out / 'dataset.json', record)
    return record


def residual_metrics(prediction, target, mask):
    residual_matrix = (flow.matrix(prediction[..., :flow.ROTATIONS, :]).swapaxes(-1, -2)
                       @ flow.matrix(target[..., :flow.ROTATIONS, :]))
    angle = np.rad2deg(np.linalg.norm(flow.vector(residual_matrix), axis=-1))
    position = np.linalg.norm(prediction[..., -1, :] - target[..., -1, :], axis=-1) * (1000 * flow.METRES_PER_UNIT)
    body_mask = mask[..., :flow.ROTATIONS]
    result = dict(body_rotation_mae_deg=float(angle[body_mask].mean()),
                  pelvis_error_mm=float(position[mask[..., -1]].mean()),
                  changed_body_joints=int(body_mask.sum()), changed_pelvis_samples=int(mask[..., -1].sum()))
    for group, ids in (('shoulder', [13, 14, 16, 17]), ('elbow', [18, 19]),
                       ('legs', [1, 2, 4, 5, 7, 8, 10, 11])):
        active = body_mask[..., ids]
        result[f'{group}_mae_deg'] = float(angle[..., ids][active].mean())
    return result


def smooth_baseline(context, mask):
    # Project the smoothed 6-D representation onto valid rotations.
    v = gaussian_filter1d(context[..., :flow.ROTATIONS * 6], 1.35, axis=1, mode='nearest')
    raw = context[..., :flow.ROTATIONS * 6].reshape(*mask.shape[:-1], flow.ROTATIONS, 3, 2)

    def complete(a):
        e1 = a[..., 0] / np.maximum(np.linalg.norm(a[..., 0], axis=-1, keepdims=True), 1e-9)
        e3 = np.cross(e1, a[..., 1])
        e3 /= np.maximum(np.linalg.norm(e3, axis=-1, keepdims=True), 1e-9)
        return np.stack((e1, np.cross(e3, e1), e3), axis=-1)

    rotation_delta = flow.vector(complete(raw).swapaxes(-1, -2) @ complete(v.reshape(raw.shape)))
    root = context[..., flow.ROTATIONS * 6:flow.ROTATIONS * 6 + 3]
    translation_delta = gaussian_filter1d(root, 1.35, axis=1, mode='nearest') - root
    return np.concatenate((rotation_delta, translation_delta[..., None, :]), axis=-2) * mask[..., None]


def atomic_checkpoint(path, state):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def train(out, epochs, device):
    torch.manual_seed(flow.SEED)
    torch.set_num_threads(4)
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
        torch.cuda.set_per_process_memory_fraction(.10)
    metadata = read(out / 'dataset.json')
    path = out / 'windows.npz'
    assert sha(path) == metadata['windows_sha256']
    with np.load(path, allow_pickle=False) as array:
        tracks = {s: tuple(torch.from_numpy(array[s + '_' + k]) for k in ('context', 'target', 'mask'))
                  for s in ('train', 'val', 'test')}
    # Keep the test data inaccessible to model selection.
    x, target, mask = tracks['train']
    model = flow.Velocity().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00045, weight_decay=.015)
    rng = torch.Generator().manual_seed(flow.SEED)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00006)
    best, history = float('inf'), []
    checkpoint = out / 'fullbody_flow.pt'
    for e in range(epochs):
        model.train()
        accumulated = torch.zeros((), device=device)
        batches = torch.randperm(len(x), generator=rng).split(flow.BATCH)
        for ids in batches:
            context, clean, repair = x[ids].to(device), target[ids].to(device), mask[ids, ..., None].to(device)
            noise = torch.randn_like(clean) * flow.SIGMA * repair
            tau = torch.rand(len(ids), device=device)
            mix = torch.lerp(noise, clean, tau[:, None, None, None])
            velocity = model(mix, tau, context)
            loss = ((velocity - (clean - noise)).square() * repair).sum() / (3 * repair.sum())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            accumulated += loss.detach()
        schedule.step()
        x_val, clean_val, mask_val = tracks['val']
        evaluation = flow.sample(model, x_val, mask_val, device)
        metrics = residual_metrics(evaluation, clean_val.numpy(), mask_val.numpy())
        score = metrics['body_rotation_mae_deg'] + .1 * metrics['pelvis_error_mm']
        row = dict(epoch=e + 1, mean_flow_loss=float(accumulated / len(batches)), val_score=score, **metrics)
        history.append(row)
        if score < best:
            best = score
            atomic_checkpoint(checkpoint, dict(state_dict=model.state_dict(), epoch=e + 1, val_score=best,
                                               model='body_pose_rectified_flow', window=flow.WINDOW))
        write(out / 'training_progress.json', dict(epoch=e + 1, epochs=epochs, history=history))
        print(row, flush=True)
    chosen = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(chosen['state_dict'])
    summary = {}
    for split in ('val', 'test'):
        x, clean, mask = tracks[split]
        pred = flow.sample(model, x, mask, device)
        summary[split] = dict(initial=residual_metrics(np.zeros_like(clean.numpy()), clean.numpy(), mask.numpy()),
                              smooth=residual_metrics(smooth_baseline(x.numpy(), mask.numpy()), clean.numpy(), mask.numpy()),
                              flow=residual_metrics(pred, clean.numpy(), mask.numpy()))
    report = dict(exit_status=0, device=str(device), epochs=epochs, selected_epoch=chosen['epoch'],
                  checkpoint_sha256=sha(checkpoint), trainable_parameters=sum(p.numel() for p in model.parameters()),
                  batch=flow.BATCH, window=flow.WINDOW, samples=metadata['windows'], frames_per_second=30,
                  integration_steps=flow.INTEGRATION_STEPS, history=history, held_out=summary,
                  training_sessions=dict(Counter(row['split'] for row in metadata['sessions'])))
    write(out / 'training.json', report)
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--epochs', type=int, default=16)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    if not (args.out / 'dataset.json').exists():
        windows(args.out)
    if not args.prepare_only:
        train(args.out, args.epochs, torch.device(args.device))
