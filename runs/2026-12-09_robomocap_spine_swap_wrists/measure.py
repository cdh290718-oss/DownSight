"""Measure wrist positions against the full official pose at the spine-swap frame."""
import argparse
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import torch

from egosmplx_pipeline import golden_d_views as display
from egosmplx_pipeline.io import read, sha, write

ROOT = Path(__file__).resolve().parents[2]
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


spine_source = ROOT / 'runs/2026-12-09_robomocap_spine_swap/compare.py'
swap = load('robo_spine_swap', spine_source)

WRISTS = np.array([20, 21])
COLORS = ((219, 200, 30), (65, 120, 255))


def official_model():
    path = ROOT / 'runs/2026-12-09_robomocap_official_pose_standard_shape/render.py'
    return load('official_standard_render', path), path


def wrist_panel(vertices, joints, faces, title, scale):
    image = swap.profile(vertices, faces, title, scale)
    xy = display.project(joints[WRISTS] @ display.SIDE, scale)
    xy[:, 1] += 34
    for point, label, color in zip(np.rint(xy).astype(int), ('L', 'R'), COLORS):
        x, y = point
        cv2.circle(image, (x, y), 5, (35, 35, 35), -1, cv2.LINE_AA)
        cv2.circle(image, (x, y), 3, color, -1, cv2.LINE_AA)
        cv2.putText(image, label, (x + 7, y + 4), cv2.FONT_HERSHEY_SIMPLEX,
                    .46, (35, 35, 35), 2, cv2.LINE_AA)
        cv2.putText(image, label, (x + 7, y + 4), cv2.FONT_HERSHEY_SIMPLEX,
                    .46, color, 1, cv2.LINE_AA)
    return image


def run(out):
    prior_path = ROOT / 'outputs/robomocap_spine_swap_20261209/results.json'
    prior = read(prior_path)
    params_path = ROOT / 'outputs/robomocap_v10h_official2d_20261209/pose.npz'
    archive = swap.WORK / 'smoothing_20261209/verified_poses.npz'
    assert sha(archive) == prior['input_sha256']['sapiens2_archive']
    assert sha(params_path) == prior['input_sha256']['official_2d_archive']
    row = next(r for r in read(swap.WORK / 'comparison.json')['rows'] if r['frame'] == swap.FRAME)
    window = read(swap.WORK / 'window.json')
    session = swap.WORK / window['session']
    assert row['frame'] == prior['frame'] == swap.FRAME
    assert row['reference_index'] == prior['reference_index']
    ref, ref_code = official_model()
    official_v, official_j, faces, official_params, _, official_meta = ref.standard_motion(session, [row], [swap.FRAME])
    assert official_meta['motion_sha256'] == prior['input_sha256']['official_motion']
    assert official_meta['camera_pose_sha256'] == prior['input_sha256']['official_camera_poses']
    assert not np.any(official_params['betas'])

    with np.load(session / 'cameras/poses.npz', allow_pickle=False) as cam:
        left_to_world = cam['T_world_left_eye'][swap.FRAME].astype(float)
    basis = np.asarray(prior['view']['basis'])
    origin = np.asarray(prior['view']['origin_in_view_m'])

    def world(points):
        return points @ left_to_world[:3, :3].T + left_to_world[:3, 3]

    def pose_view(points):
        return points @ basis - origin

    reference = pose_view(official_j[0])
    model, _ = swap.src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    assert np.array_equal(layer.faces, faces)
    ids = swap.src.v3.ref.common
    twelve = [ids.NATIVE_IDS[i] for i in ids.OBS]
    assert len(twelve) == 12 and set(WRISTS) <= set(twelve)
    spine = np.asarray(list(prior['changed_joints'].values())) - 1

    def stats(joints):
        delta = joints[:22] - reference[:22]
        errors = np.linalg.norm(delta, axis=1) * 1000
        return dict(
            mpjpe_12_mm=float(errors[twelve].mean()),
            wrist_error_3d_mm=errors[WRISTS].tolist(),
            wrist_forward_from_pelvis_mm=((joints[WRISTS, 2] - joints[0, 2]) * 1000).tolist(),
            wrist_forward_error_after_pelvis_translation_mm=(
                (delta[WRISTS, 2] - delta[0, 2]) * 1000).tolist(),
        )

    meshes, variants = {}, {}
    for label, (pose, pack) in {
        'sapiens2_v10h': swap.original_pose(archive, swap.FRAME),
        'official_2d_v10h': swap.fitted_pose(params_path),
    }.items():
        archive_variant = prior['variants'][label]
        assert swap.digest(pose) == archive_variant['original_pose_sha256'] and not pack['betas'].any()
        swapped = pose.copy()
        swapped[spine] = official_params['body_pose'][0].reshape(21, 3)[spine]
        assert swap.digest(swapped) == archive_variant['spine_swap_pose_sha256']
        v0, j0 = swap.src.mesh(layer, pose, pack)
        v1, j1 = swap.src.mesh(layer, swapped, pack)
        before, after = pose_view(world(j0)), pose_view(world(j1))
        np.testing.assert_allclose(np.linalg.norm(after[WRISTS] - before[WRISTS], axis=1) * 1000,
                                   archive_variant['wrist_center_shift_mm'], rtol=0, atol=1e-4)
        variants[label] = dict(
            original=stats(before), spine_swap=stats(after),
            wrist_forward_shift_after_swap_mm=((after[WRISTS, 2] - before[WRISTS, 2]) * 1000).tolist(),
        )
        meshes[label] = ((pose_view(world(v0)), before), (pose_view(world(v1)), after))

    scale = prior['view']['scale_px_per_m']
    comparison = (*meshes['official_2d_v10h'], (pose_view(official_v[0]), reference))
    captions = ('Official 2D v10h', 'v10h + official spine', 'Full official pose')
    panels = [wrist_panel(vertices, j, faces, label, scale)
              for (vertices, j), label in zip(comparison, captions)]
    picture = out / 'robo0216_wrist_reference.jpg'
    assert not picture.exists()
    assert cv2.imwrite(str(picture), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 94])
    results = dict(frame=swap.FRAME, side_order=['left', 'right'], clip_s=prior['clip_s'],
                   reference_index=prior['reference_index'], reference=stats(reference), variants=variants,
                   archive_sha256=dict(spine_swap=sha(prior_path), official_motion=official_meta['motion_sha256'],
                                       official_camera_poses=official_meta['camera_pose_sha256'],
                                       neutral_model=official_meta['neutral_sha256'], official_render_source=sha(ref_code)),
                   picture=dict(path=str(picture.relative_to(ROOT)), sha256=sha(picture)))
    write(out / 'results.json', results)
    print('Official reference wrist forward positions', results['reference']['wrist_forward_from_pelvis_mm'])
    for label, variant in variants.items():
        print(label, variant)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    run(args.output.resolve())
