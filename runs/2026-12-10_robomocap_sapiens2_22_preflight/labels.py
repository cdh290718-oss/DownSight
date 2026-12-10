"""Prepare the 22-point heatmap targets from the published RoboMoCap clock and poses."""
import argparse
import importlib.util
from pathlib import Path
import subprocess

import cv2
import numpy as np
import smplx
import torch
from smplx.joint_names import JOINT_NAMES

from egosmplx_pipeline.io import read, sha, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
ARCHIVE = ROOT / 'outputs/robomocap_10h_3s_20261208'
MOTION = ROOT / 'outputs/robomocap_wrist_convention_check_20261209/input/smplx.npz'
MODELS = ROOT.parent / 'EgoSMPLX/common/utils/human_model_files/smplx'
PLAN_REVISION = '56ee49398f8f3d528b912200a2ca1fc3dc926a0a'
MAP_PATH = 'runs/2026-12-10_robomocap_sapiens2_22_plan/evidence/joint_mapping.json'
EYES = ('left', 'right')
BODY_SYNC_LIMIT_MS = 4.2


def joint_reference(indices):
    with np.load(MOTION, allow_pickle=False) as source:
        assert source['valid'][indices].all()
        gender = source['gender'].item().lower()
        betas = source['betas'].reshape(1, -1)
        model_path = MODELS / f'SMPLX_{gender.upper()}.npz'
        layer = smplx.SMPLX(str(model_path), gender=gender, num_betas=betas.shape[1],
                            use_pca=False, flat_hand_mean=True).eval()
        fields = ('global_orient', 'transl', 'body_pose')
        state = {k: source[k][indices].reshape(len(indices), -1) for k in fields}
        state['betas'] = np.repeat(betas, len(indices), axis=0)
        for key, count in [('left_hand_pose', 45), ('right_hand_pose', 45), ('jaw_pose', 3),
                           ('leye_pose', 3), ('reye_pose', 3), ('expression', 10)]:
            state[key] = np.zeros((len(indices), count), dtype=np.float32)
        with torch.no_grad():
            result = layer(return_verts=False, **{k: torch.as_tensor(v, dtype=torch.float32)
                                                for k, v in state.items()})
        joints = result.joints.numpy()[:, :22]
        residual = np.linalg.norm(joints[:, 0] - source['pelvis'][indices], axis=1)
    assert float(residual.max()) < .002
    return joints, sha(model_path), float(1000 * residual.max())


def load_window(out):
    module_path = ARCHIVE / 'prepare_window.py'
    spec = importlib.util.spec_from_file_location('robo_window', module_path)
    window_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(window_module)
    window = read(ARCHIVE / 'window.json')
    rows = window['pairs']
    session = ARCHIVE / window['session']
    times_path = session / 'videos/frame_timestamps.npz'
    cameras_path = session / 'cameras/poses.npz'
    with np.load(MOTION, allow_pickle=False) as motion:
        motion_clock = motion['t']
    clocks, camera_poses, label_ids, align_ms = [], [], [], []
    for eye in EYES:
        indexes = [r[f'{eye}_frame'] for r in rows]
        with np.load(times_path, allow_pickle=False) as times, np.load(cameras_path, allow_pickle=False) as camera:
            clock = times[f'head_{eye}_eye_t'][indexes]
            assert np.allclose(clock, camera[f't_{eye}_eye'][indexes], atol=1e-6, rtol=0)
            assert camera[f'valid_{eye}_eye'][indexes].all()
            matrix = np.linalg.inv(camera[f'T_world_{eye}_eye'][indexes].astype(float))
        nearest = window_module.nearest_indices(motion_clock, clock)
        delta = np.abs(motion_clock[nearest] - clock) * 1000.
        assert float(delta.max()) <= BODY_SYNC_LIMIT_MS
        clocks.append(clock)
        camera_poses.append(matrix)
        label_ids.append(nearest)
        align_ms.append(delta)
    unique, rebuild = np.unique(label_ids, return_inverse=True)
    joint, model_hash, residual = joint_reference(unique)
    views = []
    for xyz, matrix in zip(joint[rebuild].reshape(2, len(rows), 22, 3), camera_poses):
        views.append(xyz @ matrix[:, :3, :3].transpose(0, 2, 1) + matrix[:, None, :3, 3])
    info = dict(frame_times_sha256=sha(times_path), camera_poses_sha256=sha(cameras_path),
                window_sha256=sha(ARCHIVE / 'window.json'), clock_utility_sha256=sha(module_path),
                official_motion_sha256=sha(MOTION), official_model_sha256=model_hash,
                subject_pelvis_reconstruction_max_mm=residual, frame_to_motion_delta_ms=np.stack(align_ms).tolist(),
                body_sync_limit_ms=BODY_SYNC_LIMIT_MS,
                motion_indices=np.stack(label_ids).tolist(), eye_times_s=np.stack(clocks).tolist(),
                session=window['session'])
    return rows, views, info


def project_targets(points, camera):
    depth_ok = np.isfinite(points).all(axis=-1) & (points[..., 2] > 0)
    fov = np.arctan2(np.linalg.norm(points[..., :2], axis=-1), points[..., 2])
    assert (fov[depth_ok] <= np.pi / 2).all()
    xy = np.zeros((*points.shape[:2], 2), dtype=np.float64)
    if depth_ok.any():
        result, _ = cv2.fisheye.projectPoints(points[depth_ok].reshape(-1, 1, 3).copy(), np.zeros(3), np.zeros(3),
                                             np.asarray(camera['official_opencv_fisheye_K']),
                                             np.asarray(camera['official_opencv_fisheye_D']))
        xy[depth_ok] = result.reshape(-1, 2)
    inside = np.isfinite(xy).all(axis=-1) & ((xy >= 0) & (xy < camera['size'])).all(axis=-1)
    valid = depth_ok & inside
    xy[~valid] = 0.
    return xy, valid, depth_ok


def overlay(rows, mapping, points, valid, out):
    target = out / 'overlays'
    target.mkdir()
    image_ids = {}
    for i, row in enumerate(rows):
        panels = []
        key = row['pair']
        for j, eye in enumerate(EYES):
            path = ARCHIVE / 'images' / f'{key}_{eye}.png'
            image = cv2.imread(str(path))
            assert image is not None
            image_ids[f'{key}_{eye}'] = sha(path)
            for item in mapping:
                channel = item['channel']
                if valid[i, j, channel]:
                    x, y = np.rint(points[i, j, channel]).astype(int)
                    color = (60, 215, 255) if channel >= 308 else (105, 233, 107)
                    cv2.circle(image, (x, y), 3, color, -1, cv2.LINE_AA)
                    cv2.putText(image, str(channel), (x + 5, y - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, .32, color, 1, cv2.LINE_AA)
            panels.append(image)
        name = target / f'{key}.jpg'
        assert cv2.imwrite(str(name), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 93])
    return image_ids


def main(out):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    mapping = read(out / 'joint_mapping.json')['mapping']
    assert [v['smplx_id'] for v in mapping] == list(range(22))
    assert [v['name'] for v in mapping] == list(JOINT_NAMES[:22])
    channels = [v['channel'] for v in mapping]
    assert len(set(channels)) == 22
    rows, views, proof = load_window(out)
    assert len(rows) == 90
    xy = np.zeros((len(rows), 2, 318, 2), np.float32)
    mask = np.zeros((len(rows), 2, 318), bool)
    cameras, coverage = {}, {}
    for i, (eye, xyz) in enumerate(zip(EYES, views)):
        path = ARCHIVE / f'camera_{eye}.json'
        cameras[eye] = sha(path)
        pixels, valid, depth_ok = project_targets(xyz, read(path))
        xy[:, i, channels] = pixels
        mask[:, i, channels] = valid
        coverage[eye] = {v['name']: dict(channel=v['channel'],
                                               valid=int(valid[:, j].sum()),
                                               depth_rejected=int((~depth_ok[:, j]).sum()),
                                               positive_outside=int((depth_ok[:, j] & ~valid[:, j]).sum()))
                         for j, v in enumerate(mapping)}
    assert not mask[..., 317].any() and mask[..., 308:317].any()
    input_ids = overlay(rows, mapping, xy, mask, out)
    path = out / 'targets.npz'
    np.savez_compressed(path, xy=xy, mask=mask, pairs=[r['pair'] for r in rows])
    examples = [out / 'overlays' / f"{rows[i]['pair']}.jpg" for i in (0, len(rows) // 2, len(rows) - 1)]
    head = np.stack([xyz[:, 15, 2] for xyz in views])
    write(out / 'label_verification.json', dict(
        execution_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        worktree_dirty=bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT)),
        planned_mapping_commit=PLAN_REVISION, official_mapping_sha256=sha(out / 'joint_mapping.json'),
        script_sha256=sha(Path(__file__)), exit_status=0, stereo_pairs=len(rows), views=len(input_ids),
        positive_depth_required=True, target_shape=list(xy.shape), targets_sha256=sha(path),
        source_image_sha256=input_ids, calibration_sha256=cameras, per_eye_coverage=coverage,
        head_depth_range_mm=(1000 * np.stack([head.min(axis=1), head.max(axis=1)], axis=1)).tolist(),
        unique_local_subject_count=1, overlays=[dict(path=str(p.relative_to(ROOT)), sha256=sha(p)) for p in examples],
        **proof))
    print(f'Prepared {len(rows)} stereo pairs. Positive-weight observations {int(mask.sum())}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.relative_to(ROOT / 'outputs')
    main(args.out)
