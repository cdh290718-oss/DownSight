"""Refine the three spine joints from the archived v3 estimate."""
from pathlib import Path
import sys

import numpy as np
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT/'outputs/rw100_v3_spine_smoothing_20261129'
sys.path.insert(0,str(RUN.parent/'2026-11-29_rw100_v3_torso_direction'))
from torso_direction import SHARDS, TorsoOnly, exclude_truth, prev, previous, read, sha, write
from geometry import rotation

SPINE = [2,5,8]
METHODS = {'refit':0., 'smooth_low':.0003, 'smooth_high':.001}
STEPS = 600
LR = .003
CHEST_WEIGHT = .001
SCALE_DEG = 15.


def spine_terms(local):
    lower, middle, upper = local.unbind(1)
    mats = rotation(local)
    lower_rotation, middle_rotation, upper_rotation = mats.unbind(1)
    through_middle = lower_rotation@middle_rotation
    common = torch.stack((lower,(lower_rotation@middle[...,None])[...,0],
                          (through_middle@upper[...,None])[...,0]),dim=1)
    return common[...,0], through_middle@upper_rotation


def load_source(index):
    folder = previous.checked_folder(index)
    selected = read(folder/'selection.json')
    path = folder/'selected.npz'
    assert selected['exit_status']==0 and sha(path)==selected['selected_sha256']
    poses = {r['pair']:r['index'] for r in selected['rows'] if r['mode']=='stereo_mid' and r['status']=='ok'}
    rows = [dict(r,condition='baseline') for r in read(folder/'prepared.json')['items'] if r['mode']=='stereo_mid']
    # Only these pose parameters enter kinematics and official scoring.
    required = ('body_pose','betas','global0','delta','translation')
    with np.load(path) as archive:
        params = {k:archive[k][[poses[r['pair']] for r in rows]] for k in required}
    assert not params['betas'].any()
    return folder, rows, params


def fit(index):
    source, rows, params = load_source(index)
    folder = OUT/str(index)
    folder.mkdir(parents=True,exist_ok=True)
    cfg = read(source/'protocol.json')
    model,camera = prev.ref.common.setup_model()
    problem = TorsoOnly(rows,cfg,model,camera)
    body = problem.t(params['body_pose'])
    rest = body[:,SPINE]
    global0,delta,beta,translation = [problem.t(params[k]) for k in ('global0','delta','betas','translation')]
    _, target_orientation = spine_terms(rest)
    scale = np.deg2rad(SCALE_DEG)
    chord = 2*np.sin(scale/2)
    cap = problem.t(np.deg2rad([cfg['absolute_pose_caps_deg'][f'Spine_{j}'] for j in (1,2,3)]))
    best_poses, trace = {'baseline':params['body_pose']}, {}
    for mode, weight in METHODS.items():
        values = rest.clone().requires_grad_()
        optimizer = torch.optim.Adam([values],lr=LR)
        best = rest.clone()
        best_loss = torch.full((len(rows),),float('inf'))
        best_step = torch.full((len(rows),),-1,dtype=torch.long)
        for step in range(STEPS+1):
            optimizer.zero_grad()
            current = body.clone()
            current[:,SPINE] = values
            problem.bodyvar = current[:,problem.body_ids]
            xyz, head_rot = problem.fk(current,beta,global0,delta,translation)
            loss,feasible,_ = problem.objective((xyz,head_rot,beta))
            flexion,chest = spine_terms(values)
            total_rotation_cost = CHEST_WEIGHT*((chest-target_orientation)/chord).square().sum((1,2))/4
            smoothing_cost = weight*(torch.diff(flexion,dim=1)/scale).square().mean(1)
            objective = loss+total_rotation_cost+smoothing_cost
            assert torch.isfinite(objective).all()
            with torch.no_grad():
                improved = feasible & (objective<best_loss)
                best_loss[improved] = objective[improved]
                best[improved] = values[improved]
                best_step[improved] = step
            if step==STEPS:
                break
            objective.sum().backward()
            optimizer.param_groups[0]['lr'] = LR * (1. if step<400 else .25)
            optimizer.step()
            with torch.no_grad():
                angle = values.norm(dim=-1).clamp_min(1e-8)
                values.mul_(torch.minimum(torch.ones_like(angle),cap/angle)[...,None])
        assert (best_step>=0).all()
        solution = body.clone()
        solution[:,SPINE] = best
        best_poses[mode] = solution.numpy()
        trace[mode] = dict(best_steps=best_step.tolist(),best_losses=best_loss.tolist())
    path = folder/'spine_poses.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream,**best_poses)
    write(folder/'fit.json',dict(pairs=[r['pair'] for r in rows],trace=trace,selected_sha256=sha(path),
         baseline_parameters_sha256=sha(source/'selected.npz'),baseline_selection_sha256=sha(source/'selection.json'),
         protocol_sha256=sha(source/'protocol.json'),steps=STEPS,exit_status=0))


if __name__=='__main__':
    torch.set_num_threads(1)
    sys.addaudithook(exclude_truth)
    fit(int(sys.argv[1]))
