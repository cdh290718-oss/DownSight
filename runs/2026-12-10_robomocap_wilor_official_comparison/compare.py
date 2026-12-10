"""Compare archived WiLoR hand poses with the current official release."""
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import smplx
import torch

from egosmplx_pipeline.io import read, sha, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT / 'outputs/robomocap_wilor_official_comparison_20261210'
ORIGINAL = ROOT / 'outputs/robomocap_10h_3s_20261208'
OFFICIAL = ROOT / 'outputs/robomocap_wrist_convention_check_20261209/input'
SIDES = ('left', 'right')
TIPS = [4, 8, 12, 16, 20]
COLORS = ((80, 170, 245), (235, 135, 45), (115, 210, 135), (210, 140, 200), (75, 215, 235))
sys.path.insert(0, str(RUN.parent / '2026-12-09_robomocap_silhouette_diagnosis'))
from audit_robo import src


def mat(vector):
    return Rotation.from_rotvec(vector).as_matrix()


def rv(matrix):
    return Rotation.from_matrix(matrix).as_rotvec()


def angle_between(a, b):
    return np.rad2deg(np.arccos(np.clip(a @ b, -1, 1)))


def batch_joints(layer, body, root, hands):
    zeros = torch.zeros((len(body), 3), dtype=torch.float32)
    with torch.no_grad():
        output = layer(body_pose=torch.as_tensor(body.reshape(-1, 63), dtype=torch.float32),
                       global_orient=torch.as_tensor(root, dtype=torch.float32),
                       left_hand_pose=torch.as_tensor(hands[:, :15].reshape(-1, 45), dtype=torch.float32),
                       right_hand_pose=torch.as_tensor(hands[:, 15:].reshape(-1, 45), dtype=torch.float32),
                       jaw_pose=zeros, leye_pose=zeros, reye_pose=zeros,
                       betas=torch.zeros((len(body), 10)), expression=torch.zeros((len(body), 10)))
    return output.joints.numpy().astype(float)


def project(points, camera):
    assert (points[:, 2] > 0).all()
    pixels, _ = cv2.fisheye.projectPoints(
        points.reshape(-1, 1, 3).copy(), np.zeros(3), np.zeros(3),
        np.asarray(camera['official_opencv_fisheye_K']),
        np.asarray(camera['official_opencv_fisheye_D']))
    return pixels.reshape(-1, 2)


def crop_panels(photo, projections, caption):
    labels = ('Recorded image', 'Official wrist + fingers', 'WiLoR wrist + fingers',
              'Official wrist + WiLoR fingers')
    size = 264
    wrist = projections[0][0]
    center = (wrist + projections[0][9]) / 2
    radius = np.clip(np.max(np.abs(np.vstack(projections) - center)) + 21, 52, 175)
    scale = (size - 1) / (2 * radius)
    affine = np.column_stack((scale * np.eye(2), (size - 1) / 2 - scale * center))
    base = cv2.warpAffine(photo, affine, (size, size), flags=cv2.INTER_LINEAR,
                          borderValue=(27, 27, 27))
    views = [base.copy() for _ in labels]
    for picture, points in zip(views[1:], projections):
        uv = np.rint(points * scale + affine[:, 2]).astype(np.int32)
        for finger, color in enumerate(COLORS):
            chain = uv[[0, *range(1 + 4 * finger, 5 + 4 * finger)]]
            cv2.polylines(picture, [chain], False, (24,) * 3, 5, cv2.LINE_AA)
            cv2.polylines(picture, [chain], False, color, 2, cv2.LINE_AA)
            for point in chain[1:]:
                cv2.circle(picture, point, 3, color, -1, cv2.LINE_AA)
        cv2.circle(picture, uv[0], 5, (245,) * 3, -1, cv2.LINE_AA)
    canvas = np.full((size + 61, size * len(labels), 3), 31, np.uint8)
    cv2.putText(canvas, caption, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, .58, (245,) * 3, 1, cv2.LINE_AA)
    for i, (view, label) in enumerate(zip(views, labels)):
        start = i * size
        canvas[31:31 + size, start:start + size] = view
        cv2.putText(canvas, label, (start + 9, size + 51), cv2.FONT_HERSHEY_SIMPLEX,
                    .47, (241,) * 3, 1, cv2.LINE_AA)
    return canvas


def summarize(records):
    result = {'count': len(records)}
    for metric in ('wilor_vs_official_wrist_deg', 'wilor_vs_official_palm_normal_deg',
                   'fingers_only_mpjpe_mm', 'fingers_only_tip_mean_mm', 'wrist_and_fingers_tip_mean_mm',
                   'saved_target_to_attached_deg'):
        values = np.array([r[metric] for r in records])
        result[metric] = dict(median=float(np.median(values)), p90=float(np.percentile(values, 90)),
                              max=float(values.max()))
    return result


def main():
    OUT.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    input_log = ORIGINAL / 'evidence/hands.json'
    rows = read(ORIGINAL / 'comparison.json')['rows']
    hand_log = read(input_log)['samples']
    window = read(ORIGINAL / 'window.json')
    frames = [r['frame'] for r in rows]
    indices = [r['reference_index'] for r in rows]
    pose_path = ORIGINAL / 'smoothing_20261209/verified_poses.npz'
    with np.load(pose_path, allow_pickle=False) as track:
        body, roots = track['pose'], track['global0'].reshape(-1, 3)
        assert track['frames'].tolist() == frames and not track['betas'].any()
    camera_path = ORIGINAL / window['session'] / 'cameras/poses.npz'
    with np.load(camera_path, allow_pickle=False) as cameras:
        world_to_left = np.linalg.inv(cameras['T_world_left_eye'][frames].astype(float))
    motion = OFFICIAL / 'smplx.npz'
    assert sha(motion) == '356d85a2718eca549757b4fca448f40ed888e843be088c880523ae74630a9f46'
    with np.load(motion, allow_pickle=False) as published:
        wrist_ref = world_to_left[:, None] @ published['T_world_wrist'][indices]
        finger_ref = np.concatenate((published['left_hand_pose'][indices], published['right_hand_pose'][indices]), axis=1)
        states = published['hand_state'][indices]
        state_names = published['hand_state_names']
        assert published['hand_observed'][indices].all()
        sync = np.max(abs(published['t'][indices] - [r['timestamp_s'] for r in rows])) * 1000
    transforms = {r['pair']: np.array([r['inputs']['views'][s]['camera']['left_to_view'] for s in SIDES])
                  for path in (ORIGINAL / 'body').glob('*/prepared.json') for r in read(path)['items']}
    legacy, _ = src.v3.ref.common.setup_model()
    layer = legacy.layer['neutral'].eval()
    means = layer.pose_mean.detach().numpy().reshape(-1, 3)[25:]
    neutral_pose = np.zeros((53, 3), np.float32)
    neutral_pose[23:] = -means
    _, rest = src.mesh(layer, neutral_pose, dict(betas=np.zeros(10), global0=np.zeros(3)))
    parents = layer.parents.numpy()
    weights = ROOT.parent / 'EgoSMPLX/common/utils/human_model_files/smplx/SMPLX_NEUTRAL.npz'
    flat = smplx.SMPLX(str(weights), gender='neutral', num_betas=10, use_pca=False,
                      flat_hand_mean=True).eval()
    assert np.array_equal(parents, flat.parents.numpy())
    hand_ids = src.HAND_JOINTS
    wrist_bases = np.array([src.palm_basis(rest[ids]) for ids in hand_ids])
    root = mat(body[:, 21]) @ mat(roots)
    local = mat(body[:, :21].reshape(-1, 3)).reshape(-1, 21, 3, 3)
    world = [root]
    for i, parent in enumerate(parents[1:22], 1):
        world.append(world[parent] @ local[:, i - 1])
    world = np.stack(world, axis=1)
    official_local = body[:, :21].copy()
    official_local[:, 19:21] = rv((world[:, 18:20].transpose(0, 1, 3, 2)
                                   @ wrist_ref[..., :3, :3]).reshape(-1, 3, 3)).reshape(-1, 2, 3)
    joints = {
        'official': batch_joints(flat, official_local, rv(root), finger_ref),
        'wilor': batch_joints(flat, body[:, :21], rv(root), body[:, 23:] + means),
        'fingers': batch_joints(flat, official_local, rv(root), body[:, 23:] + means),
    }
    cameras = [read(ORIGINAL / f'camera_{side}.json') for side in SIDES]
    records, previews = [], []
    for i, row in enumerate(rows):
        key = f'robo{row["frame"]:04d}'
        for n, side in enumerate(SIDES):
            detection = hand_log[key][side]
            if detection['status'] != 'WiLoR':
                continue
            eye = SIDES.index(detection['eye'])
            eye_transform = transforms[key][eye]
            path = ORIGINAL / 'hands' / f'{key}_{SIDES[eye]}_{side}.npz'
            assert sha(path) == detection['sha256']
            mirror = np.diag([-1, 1, 1]) if n == 0 else np.eye(3)
            with np.load(path, allow_pickle=False) as hand:
                native_basis = src.palm_basis(hand['rest'])
                target_palm = eye_transform[:3, :3].T @ mirror @ hand['global_orient'] @ mirror @ native_basis
                conversion = wrist_bases[n] @ native_basis.T
                target_fingers = conversion @ mirror @ hand['hand_pose'] @ mirror @ conversion.T
            actual_palm = world[i, 20 + n] @ wrist_bases[n]
            current_palm = wrist_ref[i, n, :3, :3] @ wrist_bases[n]
            transfer_delta = float(np.rad2deg(np.linalg.norm(rv(actual_palm.T @ target_palm))))
            fs = slice(n * 15, (n + 1) * 15)
            fingers_delta = float(np.max(np.abs(mat(body[i, 23:][fs] + means[fs]) - target_fingers)))
            assert transfer_delta < .01 and fingers_delta < 1e-5
            parts = [points[i, hand_ids[n]] for points in joints.values()]
            parts = [p - p[:1] for p in parts]
            diff = np.linalg.norm(parts[2] - parts[0], axis=-1) * 1000
            full_diff = np.linalg.norm(parts[1] - parts[0], axis=-1) * 1000
            record = dict(frame=row['frame'], clip_s=float(row['timestamp_s'] - rows[0]['timestamp_s']),
                          side=side, eye=SIDES[eye], tracker_state=str(state_names[states[i, n]]),
                          detection_score=detection['box']['confidence'],
                          wilor_vs_official_wrist_deg=float(np.rad2deg(np.linalg.norm(rv(current_palm.T @ actual_palm)))),
                          wilor_vs_official_palm_normal_deg=float(angle_between(current_palm[:, 2], actual_palm[:, 2])),
                          saved_target_to_attached_deg=transfer_delta, finger_transfer_max_component=fingers_delta,
                          fingers_only_mpjpe_mm=float(diff[1:].mean()), fingers_only_tip_mean_mm=float(diff[TIPS].mean()),
                          wrist_and_fingers_tip_mean_mm=float(full_diff[TIPS].mean()))
            records.append(record)
            eye_parts = [(p + wrist_ref[i, n, :3, 3]) @ eye_transform[:3, :3].T + eye_transform[:3, 3]
                         for p in parts]
            if any((p[:, 2] <= 0).any() for p in eye_parts):
                continue
            pixels = [project(p, cameras[eye]) for p in eye_parts]
            height, width = cameras[eye]['official_opencv_fisheye_size'][::-1]
            if ((pixels[0] >= 0) & (pixels[0] < [width, height])).all():
                previews.append((record, key, pixels))
    assert len(records) == 100
    sheets = []
    chosen = set()
    for side in SIDES:
        options = [p for p in previews if p[0]['side'] == side and p[0]['tracker_state'] == 'ace_sample']
        for target in (175, 85):
            record, frame, pixels = min((p for p in options if (p[0]['frame'], side) not in chosen),
                                        key=lambda p: abs(p[0]['wilor_vs_official_wrist_deg'] - target))
            chosen.add((record['frame'], side))
            photo = cv2.imread(str(ORIGINAL / 'images' / f"{frame}_{record['eye']}.png"))
            caption = (f"{record['clip_s']:.2f} s | {side.title()} hand | "
                       f"Wrist difference {record['wilor_vs_official_wrist_deg']:.0f} deg")
            sheets.append(crop_panels(photo, pixels, caption))
    gallery = OUT / 'robomocap_wilor_vs_official_hands.jpg'
    assert cv2.imwrite(str(gallery), np.vstack(sheets), [cv2.IMWRITE_JPEG_QUALITY, 96])
    evidence = dict(reference_motion_sha256=sha(motion), camera_poses_sha256=sha(camera_path),
                    own_pose_sha256=sha(pose_path), wilor_log_sha256=sha(input_log), template_sha256=sha(weights),
                    max_sync_ms=float(sync), gallery_sha256=sha(gallery), gallery_cases=sorted(chosen),
                    total=summarize(records), direct_reference_samples=summarize(
                        [r for r in records if r['tracker_state'] == 'ace_sample']),
                    per_side={side: summarize([r for r in records if r['side'] == side]) for side in SIDES},
                    frames=records, exit_status=0)
    write(OUT / 'verification.json', evidence)
    print(evidence['total'], evidence['direct_reference_samples'], flush=True)


if __name__ == '__main__':
    main()
