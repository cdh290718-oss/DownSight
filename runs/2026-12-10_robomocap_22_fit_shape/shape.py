"""Estimate one neutral SMPL-X shape from the archived stereo pixel observations."""
import argparse
from copy import copy
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares
import torch

from egosmplx_pipeline import bootstrap
from egosmplx_pipeline.camera import FishEyeCameraCalibrated
from egosmplx_pipeline.io import read, sha, write

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'outputs/robomocap_v10h_official22_full_20261209'
PRIOR_MM = 2.0
MAX_BETA = 5.0


def triangulate():
    book = read(SOURCE / 'projection_summary.json')
    names_native = np.argsort(book['joint_order_smplx'])
    cameras = [FishEyeCameraCalibrated(SOURCE / f'camera_{side}.json') for side in ('left', 'right')]
    results, gaps, hashes = [], [], []
    for batch in range(book['shards']):
        path = SOURCE / 'body' / f'input_{batch}.json'
        hashes.append(sha(path))
        for row in read(path)['items']:
            data = [row['points'][i] for i in names_native]
            assert len(data) == 22 and all(all(p['valid']) for p in data)
            xy = np.array([p['xy'] for p in data])
            transform = np.asarray(row['left_to_right'])
            rot, trans = transform[:3, :3], transform[:3, 3]
            center = -rot.T @ trans
            first = cameras[0].camera2world_ray(xy[:, 0])
            second = cameras[1].camera2world_ray(xy[:, 1]) @ rot
            points = []
            for a, b in zip(first, second):
                depths = np.linalg.lstsq(np.column_stack((a, -b)), center, rcond=None)[0]
                assert np.all(depths > 0)
                p, q = a * depths[0], center + b * depths[1]
                points.append((p + q) / 2)
                gaps.append(np.linalg.norm(p - q))
            results.append(points)
    assert hashes == book['body_input_sha256']
    return np.asarray(results), float(np.max(gaps) * 1000), hashes


def install_baked_shape(out):
    """Use the shared shape in every legacy stage that assumes beta=0."""
    beta = np.asarray(read(out / 'fitted_shape.json')['betas'], dtype=np.float32)
    assert beta.shape == (10,) and np.isfinite(beta).all() and np.any(beta)
    original = bootstrap.setup

    def setup(repo):
        model, camera = original(repo)
        neutral = model.layer['neutral']
        layer = copy(neutral)
        offset = torch.einsum('vck,k->vc', neutral.shapedirs[:, :, :10], torch.from_numpy(beta))
        layer._buffers = dict(neutral._buffers, v_template=neutral.v_template + offset)
        shaped = copy(model)
        shaped.layer = dict(model.layer, neutral=layer)
        return shaped, camera

    bootstrap.setup = setup


def estimate(out):
    from smplx.joint_names import JOINT_NAMES

    # Access is restricted to archived projections, calibration and model weights.
    def exclude_reference(event, args):
        if event == 'open' and args and isinstance(args[0], (str, Path)):
            if Path(args[0]).name in ('smplx.npz', 'reference.json'):
                raise PermissionError('The shape stage uses only 2D observations and calibration.')

    sys.addaudithook(exclude_reference)
    torch.set_num_threads(1)
    points, gap, hashes = triangulate()
    assert points.shape == (90, 22, 3)
    config = read(ROOT / 'outputs/initialization_ablation_20261109/model_paths.json')
    import os
    os.environ['EGOSMPLX_CONFIG'] = config['egosmplx_config']
    model, _ = bootstrap.setup(config['egosmplx_repo'])
    neutral = model.layer['neutral'].eval()
    parent = neutral.parents[:22].numpy()[1:]
    ids = np.arange(1, 22)
    lengths_observed = np.linalg.norm(points[:, ids] - points[:, parent], axis=2) * 1000
    target = np.median(lengths_observed, axis=0)
    rest = (neutral.J_regressor @ neutral.v_template)[:22].detach().numpy().astype(float)
    shapes = torch.einsum('jv,vck->jck', neutral.J_regressor[:22], neutral.shapedirs[:, :, :10])
    basis = shapes.detach().numpy().astype(float)

    def lengths(beta):
        joints = rest + np.einsum('jck,k->jc', basis, beta)
        return np.linalg.norm(joints[ids] - joints[parent], axis=1) * 1000

    def residual(beta):
        return np.r_[lengths(beta) - target, PRIOR_MM * beta]

    zero = np.zeros(10)
    fitted = least_squares(residual, zero, bounds=(-MAX_BETA, MAX_BETA),
                           ftol=1e-11, xtol=1e-11, gtol=1e-11)
    assert fitted.success and np.linalg.norm(residual(fitted.x)) < np.linalg.norm(residual(zero))
    estimate_mm = lengths(fitted.x)
    base_mm = lengths(zero)
    evidence = dict(
        frames=len(points), coefficients=len(fitted.x), source_body_input_sha256=hashes,
        regularizer_mm_per_beta=PRIOR_MM, abs_beta_cap=MAX_BETA,
        max_triangulation_ray_gap_mm=gap, optimizer_nfev=fitted.nfev,
        bone_mae_before_mm=float(np.mean(np.abs(base_mm-target))),
        bone_mae_after_mm=float(np.mean(np.abs(estimate_mm-target))),
        bones={JOINT_NAMES[child]: dict(target_mm=float(observed), zero_beta_mm=float(baseline),
                                     fitted_mm=float(value))
               for child, observed, baseline, value in zip(ids, target, base_mm, estimate_mm)},
    )
    write(out / 'fitted_shape.json', dict(betas=fitted.x.astype(np.float32).tolist()))
    evidence['shape_sha256'] = sha(out / 'fitted_shape.json')
    write(out / 'shape_evidence.json', evidence)
    print('Shared 22-point shape fit:', evidence['bone_mae_before_mm'],
          '->', evidence['bone_mae_after_mm'], 'mm mean bone error.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    estimate(args.out.resolve())
