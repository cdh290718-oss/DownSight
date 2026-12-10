"""Compare unity size with one isotropic scale on a frozen v10h pose."""
import argparse
import hashlib
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import torch

from egosmplx_pipeline import golden_d_views as display
from egosmplx_pipeline.io import read, sha, write

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'outputs/robomocap_v10h_official22_full_20261209'
FRAME = 216


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_panel(vertices, faces, name, direction, scale):
    image = display.panel(vertices @ direction, faces, scale)
    bar = np.full((34, display.W, 3), 42, np.uint8)
    cv2.putText(bar, name, (15, 23), cv2.FONT_HERSHEY_SIMPLEX, .55,
                (246,) * 3, 1, cv2.LINE_AA)
    return np.vstack([bar, image])


def render(out):
    shape = load('robo_still_rays', ROOT/'runs/2026-12-10_robomocap_22_fit_shape/shape.py')
    audit = load('robo_still_model', ROOT/'runs/2026-12-09_robomocap_silhouette_diagnosis/audit_robo.py')
    window = read(SOURCE/'window.json')
    frames = [row['left_frame'] for row in window['pairs']]
    index = frames.index(FRAME)
    item = window['pairs'][index]
    key = item['pair']
    points, _, source_hashes = shape.triangulate()
    target = points[index]

    model, _ = audit.src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    rest = (layer.J_regressor @ layer.v_template).detach().numpy().astype(float)[:22]
    parent = layer.parents[:22].numpy()[1:]
    representative_lengths = np.linalg.norm(rest[1:]-rest[parent], axis=1)
    target_lengths = np.linalg.norm(target[1:]-target[parent], axis=1)
    factor = float(representative_lengths @ target_lengths / (representative_lengths @ representative_lengths))
    assert np.isfinite(factor) and factor > 0

    pose_path = SOURCE/'poses'/f'{key}.npz'
    with np.load(pose_path, allow_pickle=False) as old:
        p = old['pose']
        pack = {k: old[k] for k in ('betas', 'global0')}
    assert not np.any(pack['betas'])
    pose_digest = hashlib.sha256(p.tobytes()).hexdigest()
    assert pose_digest == read(SOURCE/'rows'/f'{key}.json')['pose_sha256']
    vertices, joints = audit.src.mesh(layer, p, pack)
    vertices, joints = vertices.astype(float), joints.astype(float)
    pelvis = joints[0].copy()
    resized = pelvis + factor * (vertices-pelvis)
    resized_joints = pelvis + factor * (joints-pelvis)
    assert np.array_equal(resized_joints[0], pelvis)
    np.testing.assert_allclose(
        np.linalg.norm(resized_joints[1:22] - resized_joints[parent], axis=1),
        factor * representative_lengths, rtol=0, atol=2e-6,
    )

    guide = SOURCE/'render_verification.json'
    view = read(guide)
    basis = np.asarray(view['basis'])
    origin = np.asarray(view['origin'])
    scale = view['display_scale_px_per_m']
    track = SOURCE/window['session']/'cameras/poses.npz'
    with np.load(track, allow_pickle=False) as saved:
        matrix = saved['T_world_left_eye'][FRAME].astype(float)
    transformed = [(v @ matrix[:3, :3].T+matrix[:3, 3]) @ basis-origin for v in (vertices,resized)]
    faces = np.asarray(model.face, np.int32)
    names = ('Neutral 100%', f'Neutral {factor*100:.1f}%')
    image = np.vstack([
        np.hstack([make_panel(v, faces, f'{name} / {label}', direction, scale)
                   for name, v in zip(names, transformed)])
        for direction, label in [(np.eye(3), 'Front'), (display.SIDE, 'Side')]
    ])
    image_path = out/'robo0216_neutral_uniform_scale.jpg'
    assert not image_path.exists()
    assert cv2.imwrite(str(image_path), image, [cv2.IMWRITE_JPEG_QUALITY, 94])
    result = dict(
        frame=FRAME, clip_s=float(item['t_s']-window['pairs'][0]['t_s']), factor=factor,
        dimensions=list(image.shape[:2][::-1]), root_pelvis_shift_mm=0.,
        poses_identical=True, neutral_betas=pack['betas'].tolist(),
        standard_bone_mae_mm=float(1000*np.mean(abs(representative_lengths-target_lengths))),
        scaled_bone_mae_mm=float(1000*np.mean(abs(factor*representative_lengths-target_lengths))),
        scale_input_joints=len(target), scale_input_parent_child_edges=len(parent),
        archive_sha256=dict(pose=sha(pose_path), pose_bytes=pose_digest,
                           body_inputs=source_hashes, camera_track=sha(track), display=sha(guide)),
        picture=dict(path=str(image_path.relative_to(ROOT)), sha256=sha(image_path)),
    )
    write(out/'result.json',result)
    print(f'Frame {FRAME}: uniform scale {factor:.6f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    render(args.out.resolve())
