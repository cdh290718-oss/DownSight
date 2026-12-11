"""Conditional rectified flow over 20 body rotations and pelvis translation."""
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn


WINDOW = 48
ROTATIONS = 20
CHANNELS = ROTATIONS + 1
METRES_PER_UNIT = .20
SEED = 61211
BATCH = 48
SIGMA = .30
INTEGRATION_STEPS = 12
CONTEXT_DIM = ROTATIONS * 6 + 3 + 22 * 4 + CHANNELS
GROUPS = ((0, 3, 6, 9, 12, 15, 20), (1, 4, 7, 10), (2, 5, 8, 11),
          (13, 16, 18), (14, 17, 19))


def matrix(vec):
    return Rotation.from_rotvec(vec.reshape(-1, 3)).as_matrix().reshape(*vec.shape[:-1], 3, 3)


def vector(rot):
    return Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_rotvec().reshape(*rot.shape[:-2], 3)


def local_coordinate(root):
    # Keep the vertical direction fixed, remove the sequence's arbitrary heading.
    across = root[0, :2, 0]
    heading = np.arctan2(across[1], across[0])
    return Rotation.from_euler('z', heading).as_matrix()


def joint_track(rotations, pelvis, rest, parents):
    xs, rs = [pelvis], [rotations[:, 0]]
    for j, parent in enumerate(parents[1:], 1):
        xs.append(xs[parent] + rs[parent] @ (rest[j] - rest[parent]))
        if j < ROTATIONS:
            rs.append(rs[parent] @ rotations[:, j])
    return np.stack(xs, axis=1)


def encode(base, pelvis, observed, visibility, repair):
    root_position = pelvis[:, None, :]
    root_relative = (observed - root_position) * visibility[..., None]
    return np.concatenate((base[..., :2].reshape(len(base), -1), pelvis / METRES_PER_UNIT,
                           root_relative.reshape(len(base), -1) / METRES_PER_UNIT, visibility, repair),
                          axis=1).astype(np.float32)


def dataset_example(rot, pelvis, rest, parents, rng):
    n = len(rot)
    yaw = local_coordinate(matrix(rot[:, 0]))
    true = matrix(rot)
    true[:, 0] = yaw.T @ true[:, 0]
    position = (pelvis - pelvis[0]) @ yaw
    occlusion = np.zeros((n, CHANNELS), dtype=bool)
    for group in GROUPS:
        if rng.random() < .84:
            start = int(rng.integers(0, n - 5))
            size = int(rng.integers(6, 30))
            occlusion[start:start + size, group] = True
    occlusion |= rng.random(occlusion.shape) < .09
    if not occlusion.any():
        occlusion[n // 2, 16] = True
    times = np.linspace(0., 1., n)[:, None]
    smooth = ((1 - times[..., None]) * rng.normal(size=(1, CHANNELS, 3))
              + times[..., None] * rng.normal(size=(1, CHANNELS, 3)))
    perturb = (.28 + .32 * float(rng.random())) * smooth + .10 * rng.normal(size=smooth.shape)
    # In a minority of sampled clips the body-fit uncertainty is concentrated
    # in the upper arm's axial direction.
    if rng.random() < .55:
        side = int(rng.integers(2))
        i = 16 + side
        axis = rest[18 + side] - rest[i]
        perturb[:, i] += rng.uniform(-1.1, 1.1) * axis / np.linalg.norm(axis)
    perturb *= occlusion[..., None]
    noisy = true @ matrix(perturb[:, :ROTATIONS])
    noisy_pelvis = position + perturb[:, -1] * METRES_PER_UNIT * .65
    observations = joint_track(true, position, rest, parents)
    observations += rng.normal(0., rng.uniform(.005, .021), observations.shape)
    visibility = rng.random(observations.shape[:2]) > rng.uniform(.03, .27)
    for group in GROUPS[1:]:
        if rng.random() < .25:
            start = int(rng.integers(n - 8))
            visibility[start:start + 12, group] = False
    context = encode(noisy, noisy_pelvis, observations, visibility, occlusion)
    target = np.concatenate((vector(noisy.swapaxes(-1, -2) @ true),
                             ((position - noisy_pelvis) / METRES_PER_UNIT)[:, None]), axis=1)
    return context, target.astype(np.float32), occlusion


class Velocity(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.entry = nn.Conv1d(CONTEXT_DIM + CHANNELS * 3 + 3, width, 1)
        self.body = nn.ModuleList([
            nn.Sequential(nn.GroupNorm(8, width),
                          nn.Conv1d(width, width, 3, padding=d, dilation=d),
                          nn.SiLU(), nn.Conv1d(width, width, 1)) for d in (1, 2, 4, 8, 16)
        ])
        self.exit = nn.Conv1d(width, CHANNELS * 3, 1)

    def forward(self, x, tau, context):
        t = torch.stack((tau, torch.sin(np.pi * tau), torch.cos(np.pi * tau)), dim=-1)
        z = torch.cat((x.flatten(-2), context, t[:, None].expand(-1, x.shape[1], -1)), dim=-1)
        z = self.entry(z.transpose(1, 2))
        for layer in self.body:
            z = z + layer(z)
        return self.exit(z).transpose(1, 2).reshape_as(x)


@torch.no_grad()
def sample(model, context, mask, device, seeds=(71, 91)):
    model.eval()
    outputs = []
    for x, repair in zip(context.split(BATCH), mask.split(BATCH)):
        x, repair = x.to(device), repair[..., None].to(device)
        starts = []
        for seed in seeds:
            rng = torch.Generator(device=device).manual_seed(seed)
            z = torch.randn((*repair.shape[:-1], 3), generator=rng, device=device) * SIGMA * repair
            for i in range(INTEGRATION_STEPS):
                tau = torch.full((len(x),), i / INTEGRATION_STEPS, device=device)
                z = z + model(z, tau, x) * repair / INTEGRATION_STEPS
            starts.append(z.cpu())
        outputs.append(torch.stack(starts).mean(0))
    return torch.cat(outputs).numpy()
