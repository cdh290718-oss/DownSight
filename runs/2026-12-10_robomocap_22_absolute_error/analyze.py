"""Decompose RoboMoCap's absolute 12-joint errors without refitting poses."""
import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch

from egosmplx_pipeline.camera import FishEyeCameraCalibrated
from egosmplx_pipeline.io import read, sha, write

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL22 = ROOT / 'outputs/robomocap_v10h_official22_full_20261209'
DETECTOR = ROOT / 'outputs/robomocap_10h_3s_20261208'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mpjpe(points, target):
    return float(1000 * np.linalg.norm(points - target, axis=-1).mean())


def p5_median_p95(values):
    return np.percentile(values, [5, 50, 95], axis=0).tolist()


def transform_fit(source, target):
    pred_center = source.mean(1, keepdims=True)
    ref_center = target.mean(1, keepdims=True)
    p, t = source - pred_center, target - ref_center
    u, s, vt = np.linalg.svd(p.transpose(0, 2, 1) @ t)
    correction = np.ones((len(p), 3))
    correction[:, -1] = np.sign(np.linalg.det(u @ vt))
    rotation = (u * correction[:, None]) @ vt
    scale = (s * correction).sum(1) / np.sum(p * p, axis=(1, 2))
    signed_center = (pred_center[:, 0] - ref_center[:, 0]) * 1000
    radians = np.arccos(np.clip((np.trace(rotation, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
    optical = (source * target).sum((1, 2)) / (source * source).sum((1, 2))
    return dict(
        mpjpe_mm=dict(raw=mpjpe(source, target),
                      translation=mpjpe(p + ref_center, target),
                      rigid=mpjpe(p @ rotation + ref_center, target),
                      similarity=mpjpe((p @ rotation) * scale[:, None, None] + ref_center, target),
                      scale_from_optical_center=mpjpe(source * optical[:, None, None], target)),
        center_error_xyz_mean_mm=signed_center.mean(0).tolist(),
        center_error_norm_p5_median_p95_mm=p5_median_p95(np.linalg.norm(signed_center, axis=1)),
        rotation_p5_median_p95_deg=p5_median_p95(np.rad2deg(radians)),
        scale_p5_median_p95=p5_median_p95(scale),
        optical_scale_p5_median_p95=p5_median_p95(optical),
        mean_depth_error_by_joint_mm=((source - target)[:, :, 2].mean(0) * 1000).tolist(),
    )


def triangulate_checks(source, schedule, target12):
    headers = sorted((source / 'body').glob('input_*.json'))
    cases = {r['pair']: r for path in headers for r in read(path)['items']}
    cameras = [FishEyeCameraCalibrated(source / f'camera_{side}.json') for side in ('left', 'right')]
    joint_points = []
    for row in schedule:
        case = cases[row['pair']]
        assert np.array_equal(case['left_to_right'], row['left_to_right'])
        xy = np.array([p['xy'] for p in case['points'][:12]])
        r, t = np.asarray(case['left_to_right'])[:3, :3], np.asarray(case['left_to_right'])[:3, 3]
        center = -r.T @ t
        l = cameras[0].camera2world_ray(xy[:, 0])
        r_local = cameras[1].camera2world_ray(xy[:, 1]) @ r
        estimates = []
        for first, second in zip(l, r_local):
            depths = np.linalg.lstsq(np.column_stack((first, -second)), center, rcond=None)[0]
            assert np.all(depths > 0)
            estimates.append((first * depths[0] + center + second * depths[1]) / 2)
        joint_points.append(estimates)
    estimate = np.array(joint_points)
    return dict(mpjpe_mm=mpjpe(estimate, target12),
                max_joint_error_mm=float(np.linalg.norm(estimate - target12, axis=2).max() * 1000))


def armature_ratios(first, second, edges):
    lengths = lambda a, i, j: np.linalg.norm(a[:, i] - a[:, j], axis=1)
    return {
        label: dict(
            zero_beta_length_mm=float(lengths(first, i, j).mean() * 1000),
            official_length_mm=float(lengths(second, i, j).mean() * 1000),
            official_over_zero_beta=float((lengths(second, i, j) / lengths(first, i, j)).mean()),
        )
        for label, i, j in edges
    }


def analyze(out):
    sys.path.insert(0, str(OFFICIAL22))
    from score_window import JOINTS, references

    names = read(OFFICIAL22 / 'comparison.json')['joint_names']
    ids = [JOINTS[name] for name in names]
    window = read(OFFICIAL22 / 'window.json')
    schedule = window['pairs']
    assert len(schedule) == 90 and window == read(DETECTOR / 'window.json')
    session = OFFICIAL22 / window['session']
    views, valid, delay, indices, meta = references(ROOT, session, schedule, list(range(22)))
    assert valid.all()
    target = views[0][:, ids]
    variants = {}
    for name, source in (('official_22_points', OFFICIAL22), ('sapiens2_points', DETECTOR)):
        receipt = read(source / 'comparison.json')['summary']
        actual = np.array([read(source / 'rows' / f"{row['pair']}.json")['joints_left_m'] for row in schedule])
        stats = transform_fit(actual, target)
        np.testing.assert_allclose([stats['mpjpe_mm']['raw'], stats['mpjpe_mm']['similarity']],
                                   [receipt['mpjpe_mm'], receipt['pa_mpjpe_mm']], rtol=0, atol=1e-9)
        variants[name] = stats

    ref_source = ROOT / 'runs/2026-12-09_robomocap_official_pose_standard_shape/render.py'
    ref = load('robo_depth_official', ref_source)
    rows = read(DETECTOR / 'comparison.json')['rows']
    assert [row['reference_index'] for row in rows] == indices.tolist()
    frames = [row['left_frame'] for row in schedule]
    _, standard_world, _, official_params, _, proof = ref.standard_motion(session, rows, frames)
    assert not np.any(official_params['betas'])
    track = session / 'cameras/poses.npz'
    with np.load(track, allow_pickle=False) as saved:
        world_to_left = np.linalg.inv(saved['T_world_left_eye'][frames].astype(float))
    standard = np.einsum('fij,fkj->fki', world_to_left[:, :3, :3], standard_world[:, :22])
    standard += world_to_left[:, None, :3, 3]
    shape_only = transform_fit(standard[:, ids], target)
    segment_lengths = armature_ratios(standard, views[0], (
        ('left_thigh', 1, 4), ('right_thigh', 2, 5), ('left_shin', 4, 7), ('right_shin', 5, 8),
        ('left_upper_arm', 16, 18), ('right_upper_arm', 17, 19),
    ))
    tri = triangulate_checks(OFFICIAL22, schedule, target)
    output = dict(
        frames=len(schedule), metric_joint_order=names, variants=variants,
        official_pose_neutral_zero_beta_vs_actor_shape=shape_only,
        segment_lengths=segment_lengths, triangulation=tri,
        max_reference_time_delta_ms=float(delay.max()),
        source_sha256=dict(window=sha(OFFICIAL22/'window.json'), output=sha(OFFICIAL22/'comparison.json'),
                           detector=sha(DETECTOR/'comparison.json'), camera_track=sha(track),
                           motion=proof['motion_sha256'], neutral_model=proof['neutral_sha256'],
                           actor_model=meta['reference_model_sha256']),
    )
    write(out / 'analysis.json', output)
    for name, vals in variants.items():
        print(name, vals['mpjpe_mm'], vals['center_error_xyz_mean_mm'], vals['scale_p5_median_p95'])
    print('Shape-only:', shape_only['mpjpe_mm'], shape_only['scale_p5_median_p95'])
    print('Lengths:', segment_lengths)
    print('Triangulation:', tri)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    analyze(args.out.resolve())
