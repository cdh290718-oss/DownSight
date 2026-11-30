"""Per-candidate DPoser-X denoising residuals on the three local SMPL-X spine rotations."""
from pathlib import Path
import sys

import torch

from egosmplx_pipeline.io import read, sha

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT / 'outputs/video004_dposerx_spine_20261130'
EVIDENCE = RUN / 'evidence'
CONFIG = 'configs.wholebody.subvp.mixed.get_config'
SPINE = (2, 5, 8)
CHANNELS = [3 * joint + c for joint in SPINE for c in range(3)]
CHUNK = 16
TRAIN_DRAWS = 8
CHECKPOINT_DRAWS = 16
SCORE_DRAWS = 64
SEEDS = dict(training=2048, checkpoint=4096, audit=8192)


def backend_root():
    paths = read(ROOT / 'configs/pipeline.head01.developer.json')['paths']
    return Path(paths['egosmplx_repo'])


def model_assets():
    folder = backend_root() / 'DPoserX'
    relative = [
        'pretrained_models/wholebody/mixed/last.ckpt',
        'pretrained_models/body/BaseMLP/last.ckpt',
        'pretrained_models/hand/BaseMLP/last.ckpt',
        'pretrained_models/face/BaseMLP/last.ckpt',
        'configs/wholebody/subvp/mixed.py',
        'run/tester/wholebody/smplify.py',
        'lib/algorithms/advanced/model_wholebody.py',
        'lib/algorithms/advanced/sde_lib.py',
        'lib/dataset/utils.py',
    ]
    relative += [f'data/{key}/axis_normalize2.pt' for key in
                 ('body_data/body_normalizer', 'hand_data/hand_normalizer',
                  'face_data/jaw_normalizer', 'face_data/expression_normalizer')]
    return {path: sha(folder / path) for path in relative}


class SpinePrior:
    def __init__(self, rows):
        sys.path.insert(0, str(backend_root()))
        from DPoserX.run.tester.wholebody.smplify import DPoser

        self.original = DPoser(batch_size=rows, config_path=CONFIG).eval()
        self.rows = rows
        self.device = self.original.device
        self.t = self.original.t
        assert self.t == .1
        norm = self.original.Normalizer.normalizers['body_pose']
        assert norm.rot_rep == 'axis' and not norm.min_max and norm.normalize
        self.mean = norm.mean_poses.flatten()[CHANNELS].cpu()
        self.sd = norm.std_poses.flatten()[CHANNELS].cpu()
        assert (self.sd > 0).all()
        self.channels = torch.tensor(CHANNELS, device=self.device)

    def noise(self, draws, seed):
        assert draws % 2 == 0
        rng = torch.Generator().manual_seed(seed)
        base = torch.randn(draws // 2, self.rows, 256, generator=rng)
        # Alternate draws and their antithetic partners. Audit halves use disjoint pairs.
        return torch.stack((base, -base), dim=1).flatten(0, 1).to(self.device)

    def inputs(self, body):
        # Use the same zero extra parameters as archived SMPL-X forward kinematics.
        pad = torch.zeros((*body.shape[:-2], 193), device=body.device, dtype=body.dtype)
        return torch.cat((body.flatten(-2), pad), dim=-1).to(self.device)

    @torch.no_grad()
    def denoise(self, body, noise):
        normalized = self.original.Normalizer.offline_normalize(self.inputs(body), from_axis=True)
        batch = normalized.shape[0]
        assert batch == self.rows and normalized.shape[1] == 256
        targets, scale = [], []
        for block in noise.split(CHUNK):
            n = len(block)
            times = torch.full((n * batch,), self.t, device=self.device)
            vectors = normalized.repeat(n, 1)
            mean, std = self.original.sde.marginal_prob(vectors, times)
            noisy = mean + std[:, None] * block.flatten(0, 1)
            estimate, snr = self.original.one_step_denoise(noisy, times)
            targets.append(estimate.reshape(n, batch, -1))
            scale.append((.5 * (1 + snr.square()).sqrt()).reshape(n, batch))
        return normalized, torch.cat(targets), torch.cat(scale)

    @torch.no_grad()
    def scores(self, body, noise):
        current, denoised, weight = self.denoise(body, noise)
        squared = (current - denoised).square()
        spine = (weight * squared.index_select(-1, self.channels).mean(-1)).cpu()
        whole_body = (weight * squared[..., :63].mean(-1)).cpu()
        return spine, whole_body

    @torch.no_grad()
    def target(self, body, noise):
        _, denoised, weight = self.denoise(body, noise)
        # t is fixed across replicas, so the weighted gradient is the gradient to the mean.
        assert torch.allclose(weight, weight[:1, :1].expand_as(weight))
        return denoised.index_select(-1, self.channels).mean(0).cpu(), float(weight[0, 0])

    def loss(self, local, target, weight):
        normalized = (local.flatten(1) - self.mean) / self.sd
        return weight * (normalized - target).square().mean(-1)


def parity(prior, poses):
    seed = 222
    with torch.random.fork_rng(devices=[prior.device.index]):
        torch.cuda.manual_seed(seed)
        actual = prior.original(prior.inputs(poses))
        torch.cuda.manual_seed(seed)
        noise = torch.randn((1, prior.rows, 256), device=prior.device)
        normalized, estimate, weight = prior.denoise(poses, noise)
        reconstructed = (weight[..., None] * (normalized - estimate).square() *
                         prior.original.part_weights).sum() / prior.rows
    assert torch.allclose(actual, reconstructed, atol=1e-6, rtol=1e-5)
    fixed = prior.noise(TRAIN_DRAWS, SEEDS['training'])
    target, scale = prior.target(poses, fixed)
    local = poses[:, list(SPINE)].clone().requires_grad_()
    gradient = torch.autograd.grad(prior.loss(local, target, scale).sum(), local)[0]
    delta = torch.zeros_like(poses)
    delta[:, list(SPINE)] = local - poses[:, list(SPINE)]
    normalizer = prior.original.Normalizer
    normalized = normalizer.offline_normalize(prior.inputs(poses + delta), from_axis=True)
    _, denoised, weights = prior.denoise(poses, fixed)
    idx = prior.channels
    exact = (weights * (normalized[:, idx] - denoised[:, :, idx]).square().mean(-1)).mean(0)
    reference_grad = torch.autograd.grad(exact.sum(), local)[0]
    assert torch.isfinite(gradient).all() and gradient.norm() > 0
    assert torch.allclose(gradient, reference_grad, atol=2e-5, rtol=1e-5)
    return dict(official_loss=float(actual), reconstructed_loss=float(reconstructed),
                first_spine_gradient_norm=float(gradient.norm()),
                detached_gradient_max_abs_difference=float((gradient - reference_grad).abs().max()))
