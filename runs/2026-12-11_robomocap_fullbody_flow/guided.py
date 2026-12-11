"""Keep the learned pose correction soft during stereo-constrained fitting."""
import numpy as np
import torch
import torch.nn.functional as F


STEPS = 95


def optimize(fit, rig, base, transl, world_from_left, xy, stereo, valid, calibration,
             correction, repair, angular_prior):
    rotations, tensor = fit.rotations, fit.tensor
    original, start_mesh = rig.forward(base, transl, surface=True)
    rw, tw = world_from_left[:, :3, :3], world_from_left[:, :3, 3]
    start_world = fit.transform(original, rw, tw)
    base_px = (fit.project(original, stereo, calibration) - xy).square().sum(-1)
    shoulder_valid = valid[:, :, 16:20]
    shoulder_rmse = base_px[:, :, 16:20][shoulder_valid].mean().sqrt()
    root_fix = (rw.transpose(-1, -2) @ tensor(correction[:, -1, :, None]))[..., 0] * .20
    target = tensor(correction[:, :-1]) * .65
    active = tensor(repair[:, :-1, None])
    moving = tensor(repair[:, -1, None])
    shoulder_weight = tensor([.45, .35, .35, .5, .35, .35, .5, .35, .35, .5,
                              .25, .25, .5, 1., 1., .35, 1., 1., .40, .40])
    offset = torch.zeros_like(target, requires_grad=True)
    displacement = torch.zeros_like(transl, requires_grad=True)
    optim = torch.optim.Adam([dict(params=[offset], lr=.010), dict(params=[displacement], lr=.0014)])
    loss_trace = []
    for i in range(STEPS + 1):
        increment = .65 * (offset / .65).tanh() * active
        shift = .05 * (displacement / .05).tanh() * moving
        full = torch.cat((rotations(increment) @ base[:, :-2], base[:, -2:]), dim=1)
        j, surface = rig.forward(full, transl + shift, surface=True)
        error = (fit.project(j, stereo, calibration) - xy).square().sum(-1)
        data = ((1. + error[valid] / 16).sqrt() - 1).mean()
        shoulders = error[:, :, 16:20][shoulder_valid].mean().sqrt()
        stay = ((fit.transform(j, rw, tw) - start_world) / .020).square().mean()
        continuity = ((increment[1:] - increment[:-1]) / .16).square().mean()
        local = rig.shape_loss(surface)
        prior = (((increment - target) / .27).square() * shoulder_weight[None, :, None]).mean()
        prior += ((shift - .65 * root_fix) / .035).square().mean()
        loss = (data + .25 * stay + .20 * continuity + 1.25 * local[:2].sum()
                + .65 * local[2:].sum() + 1.4 * F.relu((shoulders - shoulder_rmse) / 2.5).square()
                + angular_prior * prior)
        if i % 25 == 0 or i == STEPS:
            loss_trace.append(dict(step=i, loss=float(loss.detach()),
                shoulder_elbow_rmse_px=float(shoulders.detach()), prior=float(prior.detach())))
        if i != STEPS:
            optim.zero_grad()
            loss.backward()
            optim.step()
            if i in (55, 77):
                for g in optim.param_groups:
                    g['lr'] *= .45
    return full.detach().numpy(), (transl + shift).detach().numpy(), loss_trace
