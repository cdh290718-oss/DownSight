"""Compare frozen v10h predictions with RoboMoCap's fitted SMPL-X reference."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import smplx
import torch

from egosmplx_pipeline.io import read, sha, write

from prepare_window import SIDES, nearest_indices


JOINTS = {'L_Hip': 1, 'R_Hip': 2, 'L_Knee': 4, 'R_Knee': 5, 'L_Ankle': 7, 'R_Ankle': 8,
          'L_Shoulder': 16, 'R_Shoulder': 17, 'L_Elbow': 18, 'R_Elbow': 19,
          'L_Wrist': 20, 'R_Wrist': 21}


def align(points, target):
    mean_from, mean_to = points.mean(axis=0), target.mean(axis=0)
    src, dst = points - mean_from, target - mean_to
    u, singular, vt = np.linalg.svd(src.T @ dst)
    signs = np.ones(3)
    signs[-1] = np.sign(np.linalg.det(u @ vt))
    rotation = (u * signs) @ vt
    scale = (singular * signs).sum() / np.sum(src**2)
    return (src @ rotation) * scale + mean_to


def knee_angles(points, names):
    angles = {}
    for prefix in ('L', 'R'):
        hip, knee, ankle = [points[names.index(prefix + '_' + part)] for part in ('Hip', 'Knee', 'Ankle')]
        upper, lower = hip - knee, ankle - knee
        cosine = np.dot(upper, lower) / (np.linalg.norm(upper) * np.linalg.norm(lower))
        angles[prefix] = float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1))))
    return angles


def references(root, session, window, ids):
    ref = session / 'motions/smplx.npz'
    with np.load(ref, allow_pickle=False) as labels:
        clock = labels['t']
        samples = np.asarray([row['t_s'] for row in window])
        indices = nearest_indices(clock, samples)
        valid = labels['valid'][indices].astype(bool)
        gender = labels['gender'].item()
        if isinstance(gender, bytes):
            gender = gender.decode('ascii')
        gender = gender.lower()
        assert gender in ('female', 'male', 'neutral')
        betas = labels['betas'].reshape(1, -1)
        filename = root.parent / 'EgoSMPLX/common/utils/human_model_files/smplx' / f'SMPLX_{gender.upper()}.npz'
        model = smplx.SMPLX(str(filename), gender=gender, num_betas=betas.shape[1],
                           use_pca=False, flat_hand_mean=True).eval()
        params = {key: labels[field][indices].reshape(len(indices), -1) for key, field in (
            ('global_orient', 'global_orient'), ('transl', 'transl'), ('body_pose', 'body_pose'))}
        params['betas'] = np.repeat(betas, len(indices), axis=0)
        for key, size in (('left_hand_pose', 45), ('right_hand_pose', 45), ('jaw_pose', 3),
                          ('leye_pose', 3), ('reye_pose', 3), ('expression', 10)):
            params[key] = np.zeros((len(indices), size), dtype=np.float32)
        with torch.no_grad():
            converted = {key: torch.as_tensor(value, dtype=torch.float32) for key, value in params.items()}
            joints = model(**converted, return_verts=False).joints.numpy()
        pelvis_residual_mm = np.linalg.norm(joints[:, 0] - labels['pelvis'][indices], axis=1) * 1000
        if np.max(pelvis_residual_mm[valid]) > 2:
            raise ValueError('Reconstruction exceeds the 2 mm published pelvis consistency check')
        nearest_ms = abs(clock[indices] - samples) * 1000
    with np.load(session / 'cameras/poses.npz', allow_pickle=False) as camera:
        world_to_view = [np.linalg.inv(camera['T_world_' + side + '_eye'][
            [row[side + '_frame'] for row in window]].astype(float)) for side in SIDES]
    views = [np.einsum('fij,fkj->fki', xform[:, :3, :3], joints[:, ids]) + xform[:, None, :3, 3]
             for xform in world_to_view]
    return refs_with_meta(views, valid, nearest_ms, indices, pelvis_residual_mm, filename)


def refs_with_meta(views, valid, nearest_ms, indices, pelvis_residual_mm, filename):
    return views, valid, nearest_ms, indices, dict(reference_model_sha256=sha(filename),
                                                   max_pelvis_reconstruction_mm=float(max(pelvis_residual_mm[valid])))


def in_view(points, calibration):
    size = np.asarray(calibration['size'])
    pixels, _ = cv2.fisheye.projectPoints(points.reshape(-1, 1, 3).copy(), np.zeros(3), np.zeros(3),
                                         np.asarray(calibration['official_opencv_fisheye_K']),
                                         np.asarray(calibration['official_opencv_fisheye_D']))
    pixels = pixels.reshape(len(points), 2)
    return ((points[:, 2] > 0) & (pixels >= 0).all(axis=1) & (pixels < size).all(axis=1))


def compare(root, output):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    window = read(output / 'window.json')['pairs']
    inputs = read(output / 'evidence/inputs.json')
    names = inputs['joint_names']
    assert len(names) == 12 and set(names) == set(JOINTS)
    session = output / read(output / 'window.json')['session']
    views, valid, delta, indices, ref_metadata = references(root, session, window, [JOINTS[name] for name in names])
    cameras = [read(output / f'camera_{side}.json') for side in SIDES]
    rows, missing = [], {}
    for i, item in enumerate(window):
        key = item['pair']
        path = output / 'rows' / (key + '.json')
        if not path.is_file() or not valid[i]:
            missing[key] = inputs['seed_failures'].get(key, 'prediction missing' if not path.is_file() else 'reference invalid')
            continue
        result = read(path)
        guess = np.asarray(result['joints_left_m'], dtype=float)
        target = views[0][i]
        assert guess.shape == target.shape and np.isfinite(guess).all()
        absolute = 1000 * np.linalg.norm(guess - target, axis=1)
        pa = 1000 * np.linalg.norm(align(guess, target) - target, axis=1)
        in_both = np.logical_and.reduce([in_view(view[i], calib) for view, calib in zip(views, cameras)])
        knee_pred, knee_ref = knee_angles(guess, names), knee_angles(target, names)
        rows.append(dict(frame=item['left_frame'], timestamp_s=item['t_s'], reference_index=int(indices[i]),
                         reference_delta_ms=float(delta[i]), mpjpe_mm=float(absolute.mean()),
                         pa_mpjpe_mm=float(pa.mean()), joints_mm=absolute.tolist(), joints_pa_mm=pa.tolist(),
                         joints_project_inside_both=in_both.tolist(), status=result['status'],
                         matched_hands=result['matched'], pose_sha256=result['pose_sha256'],
                         knee_pred_deg=knee_pred, knee_ref_deg=knee_ref))
    if not rows:
        raise RuntimeError('There are no paired predictions to score')
    per_joint = np.asarray([row['joints_mm'] for row in rows])
    per_joint_pa = np.asarray([row['joints_pa_mm'] for row in rows])
    inside = np.asarray([row['joints_project_inside_both'] for row in rows], dtype=bool)
    visibility = {}
    for label, mask in (('inside_both', inside), ('outside_at_least_one', ~inside)):
        visibility[label] = dict(joint_instances=int(mask.sum()),
                                 mpjpe_mm=float(per_joint[mask].mean()) if mask.any() else None)
    summary = dict(requested_frames=len(window), pairs=len(rows), mpjpe_mm=float(per_joint.mean()),
                   pa_mpjpe_mm=float(per_joint_pa.mean()),
                   median_frame_mpjpe_mm=float(np.median([row['mpjpe_mm'] for row in rows])),
                   max_reference_delta_ms=float(max(row['reference_delta_ms'] for row in rows)),
                   per_joint_mpjpe_mm=dict(zip(names, per_joint.mean(axis=0).tolist())),
                   knee_angle_mae_deg={side: float(np.mean([abs(row['knee_pred_deg'][side] - row['knee_ref_deg'][side])
                                                          for row in rows])) for side in ('L', 'R')},
                   geometric_image_coverage=visibility, statuses=dict(Counter(row['status'] for row in rows)),
                   matched_hands=dict(Counter(len(row['matched_hands']) for row in rows)), **ref_metadata)
    write(output / 'comparison.json', dict(summary=summary, joint_names=names, rows=rows, missing=missing,
          source=read(output / 'verification.json')['revision'],
          method='golden-d-2d-v10h', checkpoint_sha256=inputs['detection_sha256'],
          camera_sha256=inputs['cameras']))
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repository', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    compare(args.repository, args.output)
