"""Rerank archived Video 004 spine candidates and fit with a DPoser-X soft term."""
import argparse
import sys

import numpy as np
import torch

from dposer_prior import (CHECKPOINT_DRAWS, EVIDENCE, OUT, RUN, SCORE_DRAWS, SEEDS, SPINE, TRAIN_DRAWS,
                          SpinePrior, model_assets, parity)
from egosmplx_pipeline.io import read, sha, write

sys.path.insert(0, str(RUN.parent / '2026-11-30_video004_v7_network_spine'))
import fit_spine as source

WEIGHTS = {'weak': .001, 'strong': .005}
STEPS = 600
REFRESH = 5
CHECKPOINT_EVERY = 20
MATCHED_DRAWS = 32
LABELS = ('baseline', 'refit', 'left', 'right')
JOINTS = list(SPINE)


def mean_scores(prior, poses, noise):
    spine, body = prior.scores(poses, noise)
    return spine.mean(0), body.mean(0), spine


def evidence_scores(prior, poses, base_loss, noise, normalizer):
    spine, body, draws = mean_scores(prior, poses, noise)
    pairs = (draws[::2] + draws[1::2]) / 2
    return dict(spine=spine.tolist(), body=body.tolist(),
                spine_mc_standard_error=(pairs.std(0) / np.sqrt(len(pairs))).tolist(),
                combined={k: (base_loss + weight * spine / normalizer).tolist() for k, weight in WEIGHTS.items()})


def rerank(prior, archived, base_losses, noise, audit_noise, normalizer):
    data = {}
    for label, pose in archived.items():
        data[label] = evidence_scores(prior, pose, base_losses[label], noise, normalizer)
        data[label]['audit'] = evidence_scores(prior, pose, base_losses[label], audit_noise, normalizer)
    choices = {}
    poses = {}
    for strength in WEIGHTS:
        candidates = torch.stack([torch.tensor(data[label]['combined'][strength]) for label in LABELS])
        audit = torch.stack([torch.tensor(data[label]['audit']['combined'][strength]) for label in LABELS])
        selected = candidates.argmin(0)
        mode = [LABELS[i] for i in selected]
        audit_mode = [LABELS[i] for i in audit.argmin(0)]
        poses[f'rerank_{strength}'] = torch.stack([archived[name][i] for i, name in enumerate(mode)])
        choices[strength] = dict(selected=mode, audit_selected=audit_mode,
                                 stable_under_resampling=sum(a == b for a,b in zip(mode, audit_mode)))
    return dict(scores=data, rankings=choices, base_losses={k: v.tolist() for k, v in base_losses.items()}), poses


def main(smoke, matched):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    sys.addaudithook(source.exclude_truth)
    rows, params, cfg, origins = source.load_baseline()
    archive_path, archive_receipt = source.result_paths('polish')
    archived_record = read(archive_receipt)
    assert archived_record['sources'] == origins and archived_record['parameters_sha256'] == sha(archive_path)
    with np.load(archive_path) as raw:
        poses = {k: torch.from_numpy(raw[k]).float() for k in LABELS}
    body = torch.from_numpy(params['body_pose']).float()
    assert torch.equal(body, poses['baseline'])
    model, camera = source.prev.ref.common.setup_model()
    source.prev.base.fit.camera_files = lambda: source.CAMERAS
    problem = source.TorsoOnly(rows, cfg, model, camera)
    global0, delta, beta, translation = [problem.t(params[k]) for k in ('global0', 'delta', 'betas', 'translation')]
    cap = problem.t(np.deg2rad([cfg['absolute_pose_caps_deg'][f'Spine_{j}'] for j in (1, 2, 3)]))

    def evaluate(candidate):
        problem.bodyvar = candidate[:, problem.body_ids]
        xyz, head = problem.fk(candidate, beta, global0, delta, translation)
        loss, feasible, _ = problem.objective((xyz, head, beta))
        assert torch.isfinite(loss).all()
        return loss, feasible

    prior = SpinePrior(len(rows))
    check = parity(prior, poses['baseline'])
    inputs = dict(source=origins, candidate_receipt_sha256=sha(archive_receipt), candidates_sha256=sha(archive_path),
                  dposer_assets_sha256=model_assets())
    print('DPoser-X parity', check, flush=True)
    if smoke:
        write(EVIDENCE / 'model_check.json', dict(check=check, inputs=inputs, exit_status=0))
        return
    smoke_record = read(EVIDENCE / 'model_check.json')
    assert smoke_record['inputs'] == inputs and smoke_record['exit_status'] == 0
    training = prior.noise(TRAIN_DRAWS, SEEDS['training'])
    selection = prior.noise(CHECKPOINT_DRAWS, SEEDS['checkpoint'])
    audit = prior.noise(SCORE_DRAWS, SEEDS['audit'])
    baseline_score, _, _ = mean_scores(prior, body, selection)
    normalizer = float(baseline_score.median())
    assert 0 < normalizer < 1e6
    with torch.no_grad():
        base_losses = {}
        for key, value in poses.items():
            loss, feasible = evaluate(value)
            assert feasible.all()
            archived = [r['loss'][key] for r in archived_record['rows']]
            assert np.allclose(loss.numpy(), archived, atol=1e-7, rtol=1e-5)
            base_losses[key] = loss
    rank_record, reranked = rerank(prior, poses, base_losses, selection, audit, normalizer)
    rank_record = dict(rank_record, score_scale=normalizer, weights=WEIGHTS, exit_status=0)
    if matched:
        saved = read(EVIDENCE / 'rerank.json')
        assert saved['rankings'] == rank_record['rankings'] and abs(saved['score_scale'] - normalizer) < 1e-6
        training = selection = prior.noise(MATCHED_DRAWS, SEEDS['checkpoint'])
    else:
        write(EVIDENCE / 'rerank.json', rank_record)
    export = dict(baseline=body, **reranked)
    traces = {}
    for label, strength in {'control': 0., **WEIGHTS}.items():
        local = body[:, JOINTS].contiguous().clone().requires_grad_()
        optimizer = torch.optim.Adam([local], lr=source.LR)
        best = local.detach().clone()
        best_score = torch.full((len(rows),), float('inf'))
        best_step = torch.full((len(rows),), -1, dtype=torch.long)
        for step in range(STEPS + 1):
            optimizer.zero_grad()
            trial = body.clone()
            trial[:, JOINTS] = local
            loss, feasible = evaluate(trial)
            if step % CHECKPOINT_EVERY == 0:
                with torch.no_grad():
                    key = loss
                    if strength:
                        per_pose, _, _ = mean_scores(prior, trial, selection)
                        key = key + strength * per_pose / normalizer
                    better = feasible & (key < best_score)
                    best_score[better] = key[better]
                    best[better] = local[better]
                    best_step[better] = step
            if step == STEPS:
                break
            if strength:
                if step % REFRESH == 0:
                    target, snr = prior.target(trial, training)
                loss = loss + strength * prior.loss(local, target, snr) / normalizer
            loss.sum().backward()
            assert torch.isfinite(local.grad).all()
            optimizer.param_groups[0]['lr'] = source.LR * (1. if step < 400 else .25)
            optimizer.step()
            with torch.no_grad():
                angle = local.norm(dim=-1).clamp_min(1e-8)
                local.mul_(torch.minimum(torch.ones_like(angle), cap / angle)[..., None])
        assert (best_step >= 0).all()
        final = body.clone()
        final[:, JOINTS] = best
        with torch.no_grad():
            final_loss, feasible = evaluate(final)
            assert feasible.all()
        export[label] = final
        traces[label] = dict(best_step=best_step.tolist(), objective=best_score.tolist(), base_loss=final_loss.tolist(),
                             audit=evidence_scores(prior, final, final_loss, audit, normalizer))
        print(f'{label}: {len(rows)} feasible results', flush=True)
    suffix = '_matched' if matched else ''
    path = OUT / f'poses{suffix}.npz'
    with path.open('xb') as f:
        np.savez_compressed(f, **{k: v.numpy() for k,v in export.items()})
    seeds = dict(SEEDS, training=SEEDS['checkpoint']) if matched else SEEDS
    write(EVIDENCE / f'fit{suffix}.json', dict(steps=STEPS, inputs=inputs, weights=WEIGHTS, score_scale=normalizer,
          refresh_steps=REFRESH, checkpoint_steps=CHECKPOINT_EVERY, draws=dict(training=len(training),
          checkpoint=len(selection), audit=len(audit)), noise_seeds=seeds, time=prior.t, fit=traces,
          matched_training_checkpoint_noise=matched, poses_sha256=sha(path), exit_status=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument('--smoke', action='store_true')
    phase.add_argument('--matched-noise', action='store_true')
    args = parser.parse_args()
    main(args.smoke, args.matched_noise)
