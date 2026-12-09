"""Render captured per-frame v10h poses in a single fixed display coordinate system."""
import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch

from egosmplx_pipeline import golden_d_views as display
from egosmplx_pipeline.io import read, sha, write
from fit_clip import ARCHIVE, ROOT, load

VIDEO = 'robomocap_v10h_official22_raw'


def render(out):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    audit = load('robo_full_22_render_mesh',
                 ROOT / 'runs/2026-12-09_robomocap_silhouette_diagnosis/audit_robo.py')
    src = audit.src
    model, _ = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(layer.faces, np.int32)
    window = read(out / 'window.json')
    rows = window['pairs']
    session = ARCHIVE / window['session']
    guide_path = ROOT / 'outputs/robomocap_official_pose_standard_shape_20261209/verification.json'
    guide = read(guide_path)
    frames = [row['left_frame'] for row in rows]
    assert frames == guide['frames'] == list(range(149, 239))
    time = np.asarray([row['t_s'] for row in rows])
    ticks = np.rint((time - time[0]) * 60000).astype(np.int64)
    assert ticks.tolist() == guide['timing_ticks']
    end = guide['videos']['official_pose_zero_beta']['stream']['duration_ts']
    camera_path = session / 'cameras/poses.npz'
    inputs = read(out / 'projection_summary.json')
    assert sha(camera_path) == inputs['camera_pose_sha256']
    with np.load(camera_path, allow_pickle=False) as installed:
        cameras = installed['T_world_left_eye'][frames].astype(float)
    basis = np.asarray(guide['floor']['basis'])
    origin = np.asarray(guide['floor']['origin_in_view_m'])
    meshes, evidence = [], []
    for row, camera in zip(rows, cameras):
        key = row['pair']
        picked = read(out / 'rows' / f'{key}.json')
        with np.load(out / 'poses' / f'{key}.npz', allow_pickle=False) as pack:
            pose = pack['pose']
            params = {k: pack[k] for k in ('global0','betas')}
        assert not np.any(params['betas'])
        digest = hashlib.sha256(pose.tobytes()).hexdigest()
        assert digest == picked['pose_sha256']
        v, _ = src.mesh(layer, pose, params)
        meshes.append((v @ camera[:3, :3].T + camera[:3, 3]) @ basis - origin)
        evidence.append(dict(frame=row['left_frame'], pose_sha256=digest, status=picked['status'],
                             matched_hands=picked['matched']))
    center = np.array([display.CX, display.CY])
    margins = (np.array([display.W, display.H]) - center - 4, center - 4)
    limits = []
    for matrix in (np.eye(3), display.SIDE):
        all_points = np.concatenate(meshes) @ matrix
        offset = display.project(all_points, 1.) - center
        limits.append(np.maximum(offset / margins[0], -offset / margins[1]).max())
    scale = min(guide['floor']['scale_px_per_m'], 1. / max(limits))

    def panel(mesh, direction, title):
        bar = np.full((34, display.W, 3), 42, np.uint8)
        cv2.putText(bar, title, (15, 23), cv2.FONT_HERSHEY_SIMPLEX, .55, (246,) * 3, 1, cv2.LINE_AA)
        return np.vstack((bar, display.panel(mesh @ direction, faces, scale)))

    destination = out / 'frames'
    destination.mkdir(exist_ok=True)
    images = []
    for row, mesh in zip(rows, meshes):
        path = destination / f"{row['pair']}.jpg"
        image = np.hstack((panel(mesh, np.eye(3), 'Official 22 points v10h / Front'),
                           panel(mesh, display.SIDE, 'Official 22 points v10h / Side')))
        assert cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 94])
        images.append(path)
    encoder = load('robo_full_raw_encoder', ROOT / 'runs/2026-12-02_video003_v8h_temporal/encode.py')
    encoder.OUT = out
    settings = read(ROOT / 'outputs/initialization_ablation_20261109/model_paths.json')
    bins = Path(settings['body_python']).parent
    video = encoder.encode(bins, VIDEO, images, ticks, end)
    assert video['frames'] == len(rows) == 90 and end == 180000
    write(out / 'render_verification.json', dict(
        video=video, frames=evidence, inputs=inputs, basis=basis.tolist(), origin=origin.tolist(),
        display_scale_px_per_m=scale, temporal_smoothing=False, standing_constraints=False,
        projection_archive_sha256=sha(guide_path),
    ))
    print(f'Verified {len(rows)} raw frames and the complete decoded video.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    render(args.out.resolve())
