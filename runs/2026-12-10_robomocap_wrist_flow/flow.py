"""Conditional flow matching for residual wrist rotations over temporal windows."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp
from torch import nn


WINDOW = 64
WIDTH = 48
SIGMA = .25
STEPS = 12
SEED = 3719
BATCH = 32
EPOCHS = 8
LEARNING_RATE = .001
SAMPLE_SEEDS = (19, 61, 83, 137)


def matrices(vectors):
    return Rotation.from_rotvec(vectors.reshape(-1, 3)).as_matrix().reshape(*vectors.shape[:-1], 3, 3)


def vectors(matrices):
    return Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_rotvec().reshape(*matrices.shape[:-2], 3)


def arm_motion(local, parents, rest):
    """Express hand rotation and bone directions in the chest frame."""
    world = [np.broadcast_to(np.eye(3), (len(local), 3, 3))]
    for i, p in enumerate(parents[1:22], 1):
        world.append(world[p] @ local[:, i - 1])
    chest_inv = world[9].swapaxes(-1, -2)
    relative = np.stack([chest_inv @ world[j] for j in (16, 17, 18, 19, 20, 21)], axis=1)
    bones = rest[[18, 19, 20, 21]] - rest[[16, 17, 18, 19]]
    directions = (relative[:, :4] @ (bones / np.linalg.norm(bones, axis=-1, keepdims=True))[None, :, :, None])[..., 0]
    return relative[:, 4:], directions.reshape(-1, 2, 2, 3).transpose(0, 2, 1, 3)


def condition(anchors, observed, directions, side):
    """Use shortest-arc interpolation for the reference and encode support explicitly."""
    clock = np.arange(len(anchors))
    known = np.flatnonzero(observed)
    if len(known) == 0:
        raise ValueError('At least one reliable wrist anchor is needed per side')
    if len(known) == 1:
        base = np.repeat(anchors[known], len(clock), axis=0)
    else:
        base = Slerp(known, Rotation.from_matrix(anchors[known]))(clock.clip(known[0], known[-1])).as_matrix()
    # Preserve exact anchor orientations despite interpolation roundoff.
    base[known] = anchors[known]
    left = np.maximum.accumulate(np.where(observed, clock, -WINDOW))
    right = np.minimum.accumulate(np.where(observed, clock, len(clock) + WINDOW)[::-1])[::-1]
    distances = np.minimum(np.column_stack((clock - left, right - clock)), WINDOW) / WINDOW
    d = (base.swapaxes(-1, -2)[:, None] @ directions[..., None])[..., 0].reshape(len(base), 6)
    changes = np.vstack((np.zeros((1, 3)), vectors(base[:-1].swapaxes(-1, -2) @ base[1:])))
    features = np.column_stack((observed, distances, d, changes, np.full(len(base), 2 * side - 1)))
    return base, features.astype(np.float32)


def take_window(pose, directions, start, side, rng):
    end = start + WINDOW
    truth = pose[start:end, side]
    # One contiguous occlusion plus sparsity outside it. Corrupt visible samples
    # modestly to mirror a stabilized estimator, before forming anchor-relative targets.
    observed = rng.random(WINDOW) < rng.uniform(.48, .90)
    size = int(rng.integers(7, 34))
    gap = int(rng.integers(2, WINDOW - size - 1))
    observed[gap:gap + size] = False
    observed[[0, -1]] = True
    noisy = truth @ matrices(rng.normal(0., .065, size=(WINDOW, 3)))
    base, features = condition(noisy, observed, directions[start:end, side], side)
    residual = vectors(base.swapaxes(-1, -2) @ truth)
    residual[observed] = 0.
    return features, residual.astype(np.float32)


class Velocity(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Conv1d(3 + 13 + 3, WIDTH, 1)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv1d(WIDTH, WIDTH, 3, padding=d, dilation=d), nn.SiLU(),
                          nn.Conv1d(WIDTH, WIDTH, 1))
            for d in (1, 2, 4, 8, 16)
        ])
        self.output = nn.Conv1d(WIDTH, 3, 1)

    def forward(self, x, t, context):
        token = torch.stack((t, torch.sin(torch.pi * t), torch.cos(torch.pi * t)), dim=1)
        inputs = torch.cat((x, context, token[:, None].expand(-1, x.shape[1], -1)), dim=2)
        h = self.input(inputs.transpose(1, 2))
        for block in self.blocks:
            h = h + block(h)
        return self.output(h).transpose(1, 2)


def train(train_features, train_targets, valid_features, valid_targets, device):
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = Velocity().to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    x, y = (torch.from_numpy(a).to(device) for a in (train_features, train_targets))
    history = []
    for epoch in range(EPOCHS):
        model.train()
        losses = []
        for ids in torch.randperm(len(x), generator=rng).split(BATCH):
            features, target = x[ids], y[ids]
            unknown = 1. - features[..., :1]
            noise = torch.randn_like(target) * SIGMA * unknown
            tau = torch.rand(len(ids), device=device)
            point = (1. - tau[:, None, None]) * noise + tau[:, None, None] * target
            estimate = model(point, tau, features)
            loss = (((estimate - (target - noise))**2) * unknown).sum() / (3 * unknown.sum())
            optim.zero_grad()
            loss.backward()
            optim.step()
            losses.append(float(loss.detach()))
        report = dict(epoch=epoch + 1, flow_mse=float(np.mean(losses)))
        history.append(report)
        print(f'Epoch {epoch + 1}: flow loss {report["flow_mse"]:.5f}', flush=True)
    prediction = sample(model, valid_features, device)
    mask = valid_features[..., 0] == 0
    actual = matrices(valid_targets[mask])
    angles = np.linalg.norm(vectors(matrices(prediction[mask]).swapaxes(-1, -2) @ actual), axis=-1)
    interpolation = np.linalg.norm(valid_targets[mask], axis=-1)
    validation = dict(missing_count=int(mask.sum()),
                      interpolation_errors_deg=np.rad2deg(interpolation).tolist(),
                      model_errors_deg=np.rad2deg(angles).tolist())
    return model, history, validation


@torch.no_grad()
def sample(model, features, device):
    model.eval()
    predictions = []
    for batch in np.array_split(features, max(1, (len(features) + BATCH - 1) // BATCH)):
        context = torch.from_numpy(batch).to(device)
        unknown = 1. - context[..., :1]
        trajectories = []
        for seed in SAMPLE_SEEDS:
            rng = torch.Generator().manual_seed(seed)
            state = torch.randn((len(batch), batch.shape[1], 3), generator=rng).to(device) * SIGMA * unknown
            for i in range(STEPS):
                t = torch.full((len(batch),), i / STEPS, device=device)
                state = state + model(state, t, context) * unknown / STEPS
            trajectories.append(state.cpu().numpy())
        predictions.append(np.mean(trajectories, axis=0))
    return np.concatenate(predictions)
