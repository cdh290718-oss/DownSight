"""Check the full video fit and export the same body on the unmodified neutral template."""
import argparse
import hashlib
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from egosmplx_pipeline.io import read, sha, write
from fit_clip import load
from shape import ROOT, SOURCE, install_baked_shape


def verify(out):
    sys.path.insert(0, str(out))
    from score_window import JOINTS, references

    analysis = load('robo_shape_alignment', ROOT/'runs/2026-12-10_robomocap_22_absolute_error/analyze.py')
    audit = load('robo_shape_canonical_mesh',
                 ROOT/'runs/2026-12-09_robomocap_silhouette_diagnosis/audit_robo.py')
    src = audit.src
    normal_model, _ = src.v3.ref.common.setup_model()
    normal_layer = normal_model.layer['neutral'].eval()
    install_baked_shape(out)
    working_model, _ = src.v3.ref.common.setup_model()
    baked_layer = working_model.layer['neutral'].eval()
    window = read(out / 'window.json')
    pairs = window['pairs']
    reference_path = out / window['session']
    names = read(out / 'comparison.json')['joint_names']
    ids = [JOINTS[name] for name in names]
    target, valid, _, _, _ = references(ROOT, reference_path, pairs, ids)
    assert valid.all() and len(pairs) == 90
    target = target[0]

    template_check = read(out / 'shape_evidence.json')
    shape = out / 'fitted_shape.json'
    assert sha(shape) == template_check['shape_sha256']
    beta = np.array(read(shape)['betas'], np.float32)
    normals, pred, poses, global0 = [], [], [], []
    vertex_max = joint_max = 0.
    for item in pairs:
        key = item['pair']
        row = read(out / 'rows' / f'{key}.json')
        with np.load(out / 'poses' / f'{key}.npz', allow_pickle=False) as data:
            pose = data['pose']
            pack = {name: data[name] for name in ('betas', 'global0')}
        assert not np.any(pack['betas'])
        assert hashlib.sha256(pose.tobytes()).hexdigest() == row['pose_sha256']
        v0, j0 = src.mesh(baked_layer, pose, pack)
        v1, j1 = src.mesh(normal_layer, pose, dict(pack, betas=beta))
        vertex_max = max(vertex_max, float(np.linalg.norm(v0-v1, axis=1).max() * 1000))
        joint_max = max(joint_max, float(np.linalg.norm(j0[:22]-j1[:22], axis=1).max() * 1000))
        np.testing.assert_allclose(j0[ids], row['joints_left_m'], atol=2e-6, rtol=0)
        normals.append(j1[ids])
        pred.append(row['joints_left_m'])
        poses.append(pose)
        global0.append(pack['global0'])
    assert vertex_max < .01 and joint_max < .01
    np.testing.assert_allclose(normals, pred, atol=3e-6, rtol=0)
    export = out / 'serialized_shape_and_poses.npz'
    with export.open('xb') as stream:
        np.savez_compressed(stream, pose=np.stack(poses), global0=np.stack(global0), betas=beta,
                            frames=np.array([item['left_frame'] for item in pairs]))
    baseline = np.array([read(SOURCE/'rows'/f"{item['pair']}.json")['joints_left_m'] for item in pairs])
    variants = {}
    for label, points, receipt in [('fixed_zero_beta', baseline, read(SOURCE/'comparison.json')['summary']),
                                   ('shared_fitted_beta', np.asarray(pred), read(out/'comparison.json')['summary'])]:
        stats = analysis.transform_fit(points, target)
        np.testing.assert_allclose([stats['mpjpe_mm']['raw'], stats['mpjpe_mm']['similarity']],
                                   [receipt['mpjpe_mm'], receipt['pa_mpjpe_mm']], atol=1e-9, rtol=0)
        variants[label] = stats
    video = read(out / 'render_verification.json')
    key = 'robo0216'
    from egosmplx_pipeline import golden_d_views as display

    view = read(SOURCE / 'render_verification.json')
    assert np.allclose(view['basis'], video['basis']) and np.allclose(view['origin'], video['origin'])
    scale = min(view['display_scale_px_per_m'], video['display_scale_px_per_m'])
    index, = [i for i, item in enumerate(pairs) if item['pair'] == key]
    with np.load(reference_path / 'cameras/poses.npz', allow_pickle=False) as cams:
        camera = cams['T_world_left_eye'][pairs[index]['left_frame']].astype(float)
    with np.load(SOURCE / 'poses' / f'{key}.npz', allow_pickle=False) as saved:
        old = src.mesh(normal_layer, saved['pose'], {k: saved[k] for k in ('betas', 'global0')})[0]
    new = src.mesh(normal_layer, poses[index], dict(global0=global0[index], betas=beta))[0]
    faces = np.asarray(normal_layer.faces, np.int32)

    def panels(vertices, label):
        fixed = (vertices @ camera[:3, :3].T + camera[:3, 3]) @ np.asarray(view['basis']) - view['origin']
        bar = np.full((34, display.W * 2, 3), 42, np.uint8)
        for pos, direction in [(15, 'Front'), (display.W + 15, 'Side')]:
            cv2.putText(bar, f'{label} / {direction}', (pos, 23), cv2.FONT_HERSHEY_SIMPLEX,
                        .55, (246,) * 3, 1, cv2.LINE_AA)
        mesh = np.hstack([display.panel(fixed @ matrix, faces, scale)
                          for matrix in (np.eye(3), display.SIDE)])
        return np.vstack([bar, mesh])

    zero, fitted = panels(old, 'Zero beta'), panels(new, 'Fitted shared beta')
    image_path = out / 'robo0216_zero_vs_fitted_shape.jpg'
    assert cv2.imwrite(str(image_path), np.vstack([zero,fitted]), [cv2.IMWRITE_JPEG_QUALITY, 94])
    result = dict(
        frames=len(pairs), variants=variants, shape_fit=template_check,
        fitted_beta_abs_cap_hits=int(np.count_nonzero(np.isclose(abs(beta), template_check['abs_beta_cap']))),
        template_equivalence_max_mm=dict(mesh=vertex_max, body_joints=joint_max),
        video=video['video'], raw_pose_archive=dict(path=str(export.relative_to(ROOT)), sha256=sha(export)),
        comparison_image=dict(path=str(image_path.relative_to(ROOT)), sha256=sha(image_path)),
        scoring_source_sha256=dict(zero_beta=sha(SOURCE/'comparison.json'), fitted=sha(out/'comparison.json')),
    )
    write(out / 'fit_shape_comparison.json', result)
    for key, stats in variants.items():
        print(key, stats['mpjpe_mm'], stats['center_error_xyz_mean_mm'])
    print('Standard template reload max vertex/joint drift (mm):', vertex_max, joint_max)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    verify(args.out.resolve())
