"""Refine v7 spine rotations using an explicitly supplied local VPoser v2 checkpoint."""
import argparse
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
import yaml

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
sys.path.insert(0,str(RUN.parent/'2026-11-29_rw100_v3_spine_smoothing'))
from spine_smooth import (CHEST_WEIGHT, LR, SCALE_DEG, SHARDS, SPINE, STEPS, TorsoOnly,
                          exclude_truth, load_source, prev, read, rotation, sha, spine_terms, write)

CONTEXT = [i for i in range(21) if i not in (*SPINE,11,14)]
WEIGHT = .001
LATENT_WEIGHT = .0001


def network(config):
    """Use the research backend's VPoser v2 class without copying its source."""
    paths = read(ROOT/'outputs/initialization_ablation_20261109/model_paths.json')
    sys.path.insert(0,paths['egosmplx_repo'])
    vp_module = importlib.import_module('human_body_prior.models.vposer_model')
    params = yaml.safe_load(config.read_text())['model_params']
    model = vp_module.VPoser(SimpleNamespace(model_params=SimpleNamespace(**params)))
    if model.num_joints!=21 or model.latentD!=32:
        raise ValueError('Expected VPoser v2 with 21 body joints and 32 latent dimensions')
    return model.cpu().eval().requires_grad_(False)


def load_vposer(config, weights):
    if not weights.is_file():
        raise FileNotFoundError('Provide a local, trusted VPoser v2.0 checkpoint with --checkpoint')
    vp = network(config)
    # The legacy research environment uses torch 1.12, so the caller provides a trusted local file.
    checkpoint = torch.load(weights,map_location='cpu')
    tensors = checkpoint.get('state_dict',checkpoint)
    selected = {}
    for k,v in tensors.items():
        name = k[len('vp_model.'):] if k.startswith('vp_model.') else k
        if name in vp.state_dict():
            selected[name] = v
    vp.load_state_dict(selected,strict=True)
    if not all(torch.isfinite(t).all() for t in vp.state_dict().values()):
        raise ValueError('VPoser checkpoint contains non-finite values')
    return vp


def fit(index, vp, output, steps, smoke=False):
    source, rows, params = load_source(index)
    cfg = read(source/'protocol.json')
    if smoke:
        rows = rows[:1]
        params = {k:v[:1] for k,v in params.items()}
    model,camera = prev.ref.common.setup_model()
    problem = TorsoOnly(rows,cfg,model,camera)
    body = problem.t(params['body_pose'])
    initial_spine = body[:,SPINE]
    _, initial_chest = spine_terms(initial_spine)
    body_rotations = rotation(body[:,CONTEXT])
    global0,delta,beta,translation = [problem.t(params[k]) for k in ('global0','delta','betas','translation')]
    scale = 2*np.sin(np.deg2rad(SCALE_DEG)/2)
    cap = problem.t(np.deg2rad([cfg['absolute_pose_caps_deg'][f'Spine_{j}'] for j in (1,2,3)]))
    export, state = {'baseline':params['body_pose']}, {}
    for method, prior_weight in [('refit',0.),('vposer',WEIGHT)]:
        current = initial_spine.clone().requires_grad_()
        variables = [current]
        if prior_weight:
            with torch.no_grad():
                initialized = vp.encode(body.reshape(len(body),63)).mean
            latent = initialized.detach().clone().requires_grad_()
            variables.append(latent)
        optimizer = torch.optim.Adam(variables,lr=LR)
        best = current.detach().clone()
        best_loss = torch.full((len(rows),),float('inf'))
        best_step = torch.full((len(rows),),-1,dtype=torch.long)
        latent_gradient = None
        for step in range(steps+1):
            optimizer.zero_grad()
            candidate = body.clone()
            candidate[:,SPINE] = current
            problem.bodyvar = candidate[:,problem.body_ids]
            joints,head_rotation = problem.fk(candidate,beta,global0,delta,translation)
            objective,feasible,_ = problem.objective((joints,head_rotation,beta))
            _, chest = spine_terms(current)
            objective = objective + CHEST_WEIGHT*((chest-initial_chest)/scale).square().sum((1,2))/4
            if prior_weight:
                decoded = vp.decoder_net(latent).reshape(len(rows),21,3,3)
                spine_error = (decoded[:,SPINE]-rotation(current)).square().sum((2,3)).mean(1)
                context_error = (decoded[:,CONTEXT]-body_rotations).square().sum((2,3)).mean(1)
                objective = objective + prior_weight*(spine_error+context_error)/(2*scale**2)
                objective = objective + LATENT_WEIGHT*latent.square().mean(1)
            assert torch.isfinite(objective).all()
            with torch.no_grad():
                improved = feasible & (objective<best_loss)
                best[improved] = current[improved]
                best_loss[improved] = objective[improved]
                best_step[improved] = step
            if step==steps:
                break
            objective.sum().backward()
            assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in variables)
            if prior_weight and step==0:
                latent_gradient = float(latent.grad.norm())
            optimizer.param_groups[0]['lr'] = LR*(.25 if step>=400 else 1.)
            optimizer.step()
            with torch.no_grad():
                magnitude = current.norm(dim=-1).clamp_min(1e-8)
                current.mul_(torch.minimum(torch.ones_like(magnitude),cap/magnitude)[...,None])
        assert (best_step>=0).all()
        final = body.clone()
        final[:,SPINE] = best
        export[method] = final.numpy()
        state[method] = dict(selected_checkpoints=best_step.tolist(),first_latent_gradient_norm=latent_gradient)
    assert all(np.array_equal(np.delete(x,SPINE,1),np.delete(export['baseline'],SPINE,1)) for x in export.values())
    output.mkdir(parents=True,exist_ok=False)
    path = output/'body_poses.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream,**export)
    return dict(shard=index,rows=len(rows),cpu=True,steps=steps,prior_weight=WEIGHT,latent_weight=LATENT_WEIGHT,
                state=state,parameters_sha256=sha(path),baseline_sha256=sha(source/'selected.npz'),
                baseline_selection_sha256=sha(source/'selection.json'),exit_status=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--shard',type=int,choices=range(SHARDS),default=0)
    parser.add_argument('--smoke',action='store_true',help='Use synthetic weights on one frame to test wiring only')
    args = parser.parse_args()
    if args.smoke==bool(args.checkpoint):
        parser.error('Specify either a trusted --checkpoint or --smoke')
    torch.set_num_threads(1)
    torch.manual_seed(0)
    sys.addaudithook(exclude_truth)
    if args.smoke:
        vp = network(args.config)
    else:
        vp = load_vposer(args.config,args.checkpoint)
    result = fit(args.shard,vp,args.out,8 if args.smoke else STEPS,args.smoke)
    result.update(smoke_only=args.smoke,config_sha256=sha(args.config),
                  checkpoint_sha256=None if args.smoke else sha(args.checkpoint))
    if args.smoke:
        assert result['state']['vposer']['first_latent_gradient_norm']>0.
    write(args.out/'execution.json',result)
    print('Integration smoke passed' if args.smoke else 'VPoser spine fitting completed')


if __name__=='__main__':
    main()
