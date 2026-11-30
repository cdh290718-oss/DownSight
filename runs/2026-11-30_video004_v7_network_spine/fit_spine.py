"""Test raw left/right EgoSMPLX local spine rotations as starts for the same v7 objective."""
import argparse
import sys

import numpy as np
import torch

from predict import ARCHIVE, CAMERAS, KEYS, OUT, RUN, SOURCE_RUN, read, sha, write

sys.path.insert(0, str(RUN.parent / '2026-11-29_rw100_v3_spine_smoothing'))
from spine_smooth import LR, SPINE, STEPS, TorsoOnly, exclude_truth, prev

STARTS = ('refit', 'left', 'right')
OPTIONS = ('baseline', *STARTS)
PARAMETERS = ('body_pose', 'betas', 'global0', 'delta', 'translation')
EXTENDED_STEPS = 3600
POLISH_MAX_EVALS = 220
POLISH_MAX_ITERS = 160


def result_paths(stage):
    suffix = '' if stage == 'short' else f'_{stage}'
    return OUT / f'fit_poses{suffix}.npz', RUN / 'evidence' / f'fit{suffix}.json'


def polish(warm, evaluate, restrict):
    local = warm.detach().contiguous().clone().requires_grad_()
    optimizer = torch.optim.LBFGS([local], lr=1., max_iter=POLISH_MAX_ITERS, max_eval=POLISH_MAX_EVALS,
                                  history_size=20, line_search_fn='strong_wolfe', tolerance_grad=1e-9)
    best = torch.empty_like(local)
    best_loss = torch.full((len(local),), float('inf'))
    best_evaluation = torch.full((len(local),), -1, dtype=torch.long)
    evaluations = 0

    def closure():
        nonlocal evaluations
        optimizer.zero_grad()
        limited = restrict(local)
        loss, feasible = evaluate(limited)
        with torch.no_grad():
            better = feasible & (loss < best_loss)
            best_loss[better] = loss[better]
            best_evaluation[better] = evaluations
            best[better] = limited[better]
            evaluations += 1
        total = loss.sum()
        total.backward()
        assert torch.isfinite(local.grad).all()
        return total

    optimizer.step(closure)
    assert (best_evaluation >= 0).all()
    return best, best_loss, dict(evaluations=evaluations, best_evaluation=best_evaluation.tolist())


def load_baseline():
    source = ARCHIVE / 'fit/1'
    receipt = read(SOURCE_RUN / 'evidence/inputs.json')
    assert sha(source / 'prepared.json') == receipt['shards']['1']
    assert sha(source / 'protocol.json') == receipt['protocol_sha256']
    assert [sha(p) for p in CAMERAS] == receipt['cameras']
    pose = source / 'selected.npz'
    indexed = read(source / 'selected.json')
    diag = read(source / 'diagnostic_20000.json')
    assert [r['pair'] for r in indexed] == KEYS == [r[0] for r in diag['ids']]
    assert all(diag['selected_feasible']) and all('failed' not in pick for pick in indexed)
    selected_hash = sha(pose)
    archived = read(SOURCE_RUN / 'evidence/wrists.json')
    assert archived['fits'][1]['selected_sha256'] == selected_hash
    with np.load(pose) as data:
        params = {k: data[k][[r['offset'] + 2 for r in indexed]] for k in PARAMETERS}
    assert not params['betas'].any()
    rows = read(source / 'prepared.json')['items']
    assert [r['pair'] for r in rows] == KEYS
    source_hashes = dict(baseline=selected_hash, prepared=receipt['shards']['1'],
                         protocol=receipt['protocol_sha256'], cameras=receipt['cameras'],
                         baseline_selection=sha(source / 'selected.json'))
    return rows, params, read(source / 'protocol.json'), source_hashes


def network_starts():
    receipt_path = RUN / 'evidence/prediction.json'
    predictions = read(receipt_path)
    assert predictions['original_network_only'] and predictions['exit_status'] == 0
    source_inputs = read(SOURCE_RUN / 'evidence/inputs.json')
    seeds = {}
    for i, side in enumerate(('left', 'right')):
        group = predictions['views'][side]
        assert group['exit_status'] == 0 and group['mode'] == 'full_image' and set(group['files']) == set(KEYS)
        per_eye = []
        for pair in KEYS:
            record = group['files'][pair]
            assert record['image_sha256'] == source_inputs['cases'][pair]['images'][i]
            path = OUT / f'network_{side}' / 'smplx' / record['file']
            assert sha(path) == record['npz_sha256']
            with np.load(path) as prediction:
                body = prediction['body_pose']
                assert body.shape == (21, 3) and np.isfinite(body).all()
                per_eye.append(body[SPINE])
        seeds[side] = np.stack(per_eye)
    return seeds, sha(receipt_path)


def main(stage):
    torch.set_num_threads(1)
    sys.addaudithook(exclude_truth)
    rows, params, cfg, sources = load_baseline()
    seeds, seed_sha = network_starts()
    model, camera = prev.ref.common.setup_model()
    prev.base.fit.camera_files = lambda: CAMERAS
    problem = TorsoOnly(rows, cfg, model, camera)
    body = problem.t(params['body_pose'])
    global0, delta, beta, translation = [problem.t(params[k]) for k in ('global0', 'delta', 'betas', 'translation')]
    cap_deg = [cfg['absolute_pose_caps_deg'][f'Spine_{j}'] for j in (1, 2, 3)]
    cap = problem.t(np.deg2rad(cap_deg))
    steps = STEPS if stage == 'short' else EXTENDED_STEPS
    warm_starts, warm_sha = {}, None
    if stage == 'polish':
        warm_path, warm_receipt = result_paths('extended')
        previous = read(warm_receipt)
        warm_sha = sha(warm_receipt)
        assert previous['prediction_sha256'] == seed_sha and previous['sources'] == sources
        assert previous['parameters_sha256'] == sha(warm_path)
        with np.load(warm_path) as warm_file:
            warm_starts = {k: problem.t(warm_file[k][:, SPINE]) for k in STARTS}

    def restrict(local):
        norm = local.norm(dim=-1).clamp_min(1e-8)
        return local * torch.minimum(torch.ones_like(norm), cap / norm)[..., None]

    def evaluate(local):
        current = body.clone()
        current[:, SPINE] = local
        problem.bodyvar = current[:, problem.body_ids]
        xyz, head = problem.fk(current, beta, global0, delta, translation)
        loss, feasible, _ = problem.objective((xyz, head, beta))
        assert torch.isfinite(loss).all()
        return loss, feasible

    with torch.no_grad():
        baseline_loss, baseline_feasible = evaluate(body[:, SPINE])
    assert baseline_feasible.all()
    losses = {'baseline': baseline_loss.numpy()}
    poses = {'baseline': params['body_pose']}
    results = {}
    for label in STARTS:
        given = body[:, SPINE].clone() if label == 'refit' else problem.t(seeds[label])
        if stage == 'polish':
            best, best_loss, results[label] = polish(warm_starts[label], evaluate, restrict)
            results[label]['input_spine_axis_angle_deg'] = np.rad2deg(given.numpy()).tolist()
            value = body.clone()
            value[:, SPINE] = best
            poses[label] = value.numpy()
            losses[label] = best_loss.numpy()
            assert np.all(losses[label] <= [r['loss'][label] + 1e-7 for r in previous['rows']])
            continue
        local = restrict(given).detach().requires_grad_()
        optimizer = torch.optim.Adam([local], lr=LR)
        best_steps = torch.full((len(rows),), -1, dtype=torch.long)
        best_loss = torch.full((len(rows),), float('inf'))
        best = torch.empty_like(local)
        feasible_steps = torch.zeros(len(rows), dtype=torch.long)
        checkpoints = {}
        for step in range(steps + 1):
            optimizer.zero_grad()
            loss, feasible = evaluate(local)
            with torch.no_grad():
                if step == 0:
                    initial_loss = loss.tolist()
                    initial_feasible = feasible.tolist()
                feasible_steps += feasible
                better = feasible & (loss < best_loss)
                best_steps[better] = step
                best_loss[better] = loss[better]
                best[better] = local[better]
                if step in (STEPS, steps * 2 // 3, steps):
                    checkpoints[step] = best_loss.tolist()
            if step == steps:
                break
            loss.sum().backward()
            assert torch.isfinite(local.grad).all()
            optimizer.param_groups[0]['lr'] = LR * (1. if step < steps * 2 // 3 else .25)
            optimizer.step()
            with torch.no_grad():
                local.copy_(restrict(local))
        if not (best_steps >= 0).all():
            raise RuntimeError(f'{label} did not find a feasible spine pose for all pairs')
        value = body.clone()
        value[:, SPINE] = best
        poses[label] = value.numpy()
        losses[label] = best_loss.numpy()
        results[label] = dict(initial_loss=initial_loss, initial_feasible=initial_feasible,
                              feasible_steps=feasible_steps.tolist(), best_steps=best_steps.tolist(),
                              checkpoints=checkpoints,
                              input_spine_axis_angle_deg=np.rad2deg(given.numpy()).tolist(),
                              clipped_spine_joints=(np.linalg.norm(np.rad2deg(given.numpy()), axis=-1) > cap_deg).sum(1).tolist())
    winners = np.argmin(np.stack([losses[k] for k in OPTIONS]), axis=0)
    selected = [OPTIONS[i] for i in winners]
    network = np.where(losses['left'] <= losses['right'], 'left', 'right').tolist()
    path, report = result_paths(stage)
    with path.open('xb') as f:
        np.savez_compressed(f, **poses)
    write(report, dict(rows=[dict(pair=k, winner=selected[i], best_network=network[i],
          loss={label: float(v[i]) for label, v in losses.items()}) for i, k in enumerate(KEYS)],
          parameters_sha256=sha(path), sources=sources, prediction_sha256=seed_sha, controls=results,
          steps=steps, lr=LR, angle_caps_deg=cap_deg, fixed_non_spine=True, stage=stage,
          polish=dict(warm_receipt_sha256=warm_sha, max_iter=POLISH_MAX_ITERS, max_eval=POLISH_MAX_EVALS)
          if stage == 'polish' else None, exit_status=0))
    print('Selections:', list(zip(KEYS, selected)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('short', 'extended', 'polish'), default='short')
    main(parser.parse_args().stage)
