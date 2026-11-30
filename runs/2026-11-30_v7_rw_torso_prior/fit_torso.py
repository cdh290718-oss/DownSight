"""Locally refine v7 spine rotations with a frozen RW-trained conditional prior."""
import argparse
import sys

import numpy as np
import torch
from torch.nn.functional import huber_loss

from prior import EVIDENCE, NATIVE, OUT, RUN, ROOT, Prior, describe, read, sha, twist, write

sys.path.insert(0, str(RUN.parent / '2026-11-29_rw100_v3_spine_smoothing'))
from spine_smooth import CHEST_WEIGHT, LR, SCALE_DEG, SHARDS, SPINE, STEPS, TorsoOnly, exclude_truth, prev, spine_terms

WEIGHTS = {'refit': 0., 'rw_soft': .001, 'rw_strong': .004}
PARAMETERS = ('body_pose', 'betas', 'global0', 'delta', 'translation')
VIDEO = RUN.parent / '2026-11-29_video003_midshoulder_native_wilor'


def load_case(index):
    if index == 'video003':
        source = ROOT / 'outputs/video003_midshoulder_native_wilor_20261129/fit/0'
        receipt = read(VIDEO / 'evidence/inputs.json')
        assert sha(source / 'prepared.json') == receipt['shards']['0']
        assert sha(source / 'protocol.json') == receipt['protocol_sha256']
        sys.path.insert(0, str(RUN.parent / '2026-11-25_realvideo4_dv3'))
        from fileset import cameras
        assert [sha(p) for p in cameras()] == receipt['cameras']
        selection = source / 'selected.json'
        picks = {r['pair']: r['offset'] + 2 for r in read(selection) if 'failed' not in r}
        diagnostic = read(source / 'diagnostic_20000.json')
        assert len(picks) == 10 and all(diagnostic['selected_feasible'])
    else:
        source = ROOT / 'outputs/golden_d_v7_rw100' / index
        selection = source / 'selection.json'
        saved = read(selection)
        assert saved['method_id'] == 'golden-d-2d-v7' and saved['exit_status'] == 0
        assert saved['selected_sha256'] == sha(source / 'selected.npz')
        picks = {r['pair']: r['index'] for r in saved['rows'] if r['status'] == 'ok'}
        cameras = prev.ref.camera_files
        assert [sha(p) for p in cameras()] == read(RUN.parent / '2026-11-29_v3_midshoulder_head100/evidence/inputs.json')['cameras']
    rows = read(source / 'prepared.json')['items']
    assert set(picks) == {r['pair'] for r in rows} and len(picks) == len(rows)
    indices = [picks[r['pair']] for r in rows]
    with np.load(source / 'selected.npz') as archive:
        params = {k: archive[k][indices] for k in PARAMETERS}
    assert not params['betas'].any()
    sources = dict(prepared_sha256=sha(source / 'prepared.json'), protocol_sha256=sha(source / 'protocol.json'),
                   selection_sha256=sha(selection), baseline_sha256=sha(source / 'selected.npz'),
                   cameras=[sha(p) for p in cameras()])
    return rows, params, read(source / 'protocol.json'), cameras, sources


def fit(index, steps, destination):
    receipt = read(EVIDENCE / 'training.json')
    bank = OUT / 'neighbours.npz'
    assert sha(bank) == receipt['bank_sha256']
    with np.load(bank) as data:
        prior = Prior(data)
    rows, params, cfg, cameras, sources = load_case(index)
    model, camera = prev.ref.common.setup_model()
    fit_backend = prev.base.fit
    fit_backend.camera_files = cameras
    problem = TorsoOnly(rows, cfg, model, camera)
    body = problem.t(params['body_pose'])
    original = body[:, SPINE]
    global0, delta, beta, translation = [problem.t(params[k]) for k in ('global0', 'delta', 'betas', 'translation')]
    _, chest0 = spine_terms(original)
    with torch.no_grad():
        initial, _ = problem.fk(body, beta, global0, delta, translation)
        features, initial_twist = describe(initial[:, NATIVE].double())
    center, sigma, radius = prior.predict(features)
    confidence = np.minimum(1., receipt['validation']['radius_quantiles'][1] / radius.clip(1e-8))**2
    target = problem.t(center)
    width = problem.t(sigma)
    strength = problem.t(confidence)
    chord = 2 * np.sin(np.deg2rad(SCALE_DEG) / 2)
    cap = problem.t(np.deg2rad([cfg['absolute_pose_caps_deg'][f'Spine_{j}'] for j in (1, 2, 3)]))
    poses, results = {'baseline': params['body_pose']}, {}
    for label, weight in WEIGHTS.items():
        local = original.clone().requires_grad_()
        optimizer = torch.optim.Adam([local], lr=LR)
        best = original.clone()
        best_loss = torch.full((len(rows),), float('inf'))
        best_step = torch.full((len(rows),), -1, dtype=torch.long)
        gradient = None
        for step in range(steps + 1):
            optimizer.zero_grad()
            candidate = body.clone()
            candidate[:, SPINE] = local
            problem.bodyvar = candidate[:, problem.body_ids]
            xyz, head_rotation = problem.fk(candidate, beta, global0, delta, translation)
            loss, feasible, _ = problem.objective((xyz, head_rotation, beta))
            _, chest = spine_terms(local)
            stabilization = CHEST_WEIGHT * ((chest - chest0) / chord).square().sum((1, 2)) / 4
            gap = twist(xyz[:, NATIVE]) - target
            normalized = torch.atan2(gap.sin(), gap.cos()) / width
            penalty = strength * huber_loss(normalized, torch.zeros_like(normalized), reduction='none')
            objective = loss + stabilization + weight * penalty
            assert torch.isfinite(objective).all()
            with torch.no_grad():
                better = feasible & (objective < best_loss)
                best_loss[better] = objective[better]
                best_step[better] = step
                best[better] = local[better]
            if step == steps:
                break
            if weight and step == 0:
                gradient = float(torch.autograd.grad(penalty.sum(), local, retain_graph=True)[0].norm())
                assert np.isfinite(gradient) and gradient > 0
            objective.sum().backward()
            assert torch.isfinite(local.grad).all()
            optimizer.param_groups[0]['lr'] = LR * (1. if step < 400 else .25)
            optimizer.step()
            with torch.no_grad():
                angle = local.norm(dim=-1).clamp_min(1e-8)
                local.mul_(torch.minimum(torch.ones_like(angle), cap / angle)[..., None])
        assert (best_step >= 0).all()
        final = body.clone()
        final[:, SPINE] = best
        poses[label] = final.numpy()
        results[label] = dict(best_steps=best_step.tolist(), best_losses=best_loss.tolist(),
                              initial_prior_gradient=gradient)
    destination.mkdir(parents=True, exist_ok=False)
    path = destination / 'poses.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream, **poses)
    context = [dict(pair=row['pair'], center_deg=float(np.rad2deg(center[i])),
                    baseline_twist_deg=float(np.rad2deg(initial_twist[i])),
                    sigma_deg=float(np.rad2deg(sigma[i])), radius=float(radius[i]),
                    confidence=float(confidence[i])) for i, row in enumerate(rows)]
    write(destination / 'fit.json', dict(index=index, rows=context, steps=steps, sources=sources,
          bank_sha256=receipt['bank_sha256'], pose_sha256=sha(path), traces=results, exit_status=0))
    print(f'{index}: {len(rows)} pairs; {steps} steps; all selected checkpoints feasible', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shard', choices=(*map(str, range(SHARDS)), 'video003'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    sys.addaudithook(exclude_truth)
    destination = OUT / (f'smoke_{args.shard}' if args.smoke else args.shard)
    fit(args.shard, 8 if args.smoke else STEPS, destination)
