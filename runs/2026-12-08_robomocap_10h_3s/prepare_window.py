"""Bind a three-second RoboMoCap window to the stereo and body timebases."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from numpy.polynomial import Polynomial


SESSION = 'actions/dynamic_recovery/DR03/session_007'
SIDES = ('left', 'right')
START_S = 5.0
DURATION_S = 3.0


def nearest_indices(sorted_times, query):
    right = np.minimum(np.searchsorted(sorted_times, query), len(sorted_times) - 1)
    left = np.maximum(right - 1, 0)
    return np.where(abs(sorted_times[left] - query) <= abs(sorted_times[right] - query), left, right)


def calibration(sample, meta):
    filename = sample / 'calibration' / meta['device_ids']['main'] / 'camera_calibration_server.json'
    cameras = json.loads(filename.read_text(encoding='utf-8'))['cameras']
    eyes = [cameras[side + '_eye'] for side in SIDES]
    if any(eye['distortion_model'] != 'equidistant' for eye in eyes):
        raise ValueError('The calibrated eye cameras must use equidistant distortion')
    left, right = [np.asarray(eye['extrinsics']['T_cam_imu'], dtype=float) for eye in eyes]
    return eyes, right @ np.linalg.inv(left)


def window(sample):
    session = sample / SESSION
    meta = json.loads((session / 'meta.json').read_text(encoding='utf-8'))
    eyes, static_transform = calibration(sample, meta)
    with np.load(session / 'videos/frame_timestamps.npz') as times:
        left = times['head_left_eye_t']
        right = times['head_right_eye_t']
        start = int(np.searchsorted(left, START_S))
        end = int(np.searchsorted(left, START_S + DURATION_S))
        left_indices = np.arange(start, end)
        right_indices = nearest_indices(right, left[left_indices])
    indices = (left_indices, right_indices)
    if len(left_indices) != 90 or np.any(np.diff(right_indices) != 1):
        raise ValueError('Expected 90 consecutive, unique stereo pairs')
    with np.load(session / 'cameras/poses.npz') as poses:
        transforms = []
        for side, selected, frame_times in zip(SIDES, indices, (left, right)):
            if not np.allclose(poses['t_' + side + '_eye'][selected], frame_times[selected], atol=1e-6, rtol=0):
                raise ValueError('Frame and camera timestamps differ')
            if not np.all(poses['valid_' + side + '_eye'][selected]):
                raise ValueError('A selected camera pose is invalid')
            transforms.append(poses['T_world_' + side + '_eye'][selected].astype(float))
    observed_transform = np.linalg.inv(transforms[1]) @ transforms[0]
    rotation_delta = observed_transform[:, :3, :3] @ static_transform[:3, :3].T
    angles = np.arccos(np.clip((np.trace(rotation_delta, axis1=1, axis2=2) - 1) / 2, -1, 1))
    translation_delta = np.linalg.norm(observed_transform[:, :3, 3] - static_transform[:3, 3], axis=1)
    rows = [dict(pair=f'robo{li:04d}', left_frame=int(li), right_frame=int(ri),
                 t_s=float(left[li]), stereo_delta_ms=float(1000 * abs(left[li] - right[ri])),
                 left_to_right=transform.tolist())
            for li, ri, transform in zip(*indices, observed_transform)]
    evidence = dict(session=SESSION, requested_interval_s=[START_S, START_S + DURATION_S],
                    pairs=rows, max_stereo_delta_ms=max(row['stereo_delta_ms'] for row in rows),
                    calibrated_left_to_right=static_transform.tolist(),
                    stereo_baseline_mm=float(1000 * np.linalg.norm(static_transform[:3, 3])),
                    tracked_vs_calibrated_rotation_deg_max=float(np.rad2deg(angles).max()),
                    tracked_vs_calibrated_translation_mm_max=float(1000 * translation_delta.max()))
    return session, eyes, evidence


def camera_json(eye, side):
    """Express the published Kannala–Brandt model in DownSight's pixel convention."""
    intrinsic = eye['intrinsics']
    fx, fy, cx, cy = [intrinsic[key] for key in ('fx', 'fy', 'cx', 'cy')]
    width, height = intrinsic['width'], intrinsic['height']
    distortion = np.asarray(eye['distortion_coeffs'], dtype=float)
    angular = Polynomial([0, 1, 0, distortion[0], 0, distortion[1],
                          0, distortion[2], 0, distortion[3]])
    projection = fy * angular(Polynomial([np.pi / 2, 1]))
    theta = np.linspace(0, 1.8, 8193)
    radius = fy * angular(theta)
    if np.any(np.diff(radius) <= 0):
        raise ValueError('The published distortion is not monotone over the fitting domain')
    height_on_ray = np.full_like(theta, -fy)
    height_on_ray[1:] = -radius[1:] / np.tan(theta[1:])
    even = Polynomial.fit(radius**2, height_on_ray, 6).convert()
    inverse = np.zeros(2 * len(even.coef) - 1)
    inverse[::2] = even.coef
    fitted_angle = np.arctan2(radius, -Polynomial(inverse)(radius))
    if np.max(np.abs(fitted_angle - theta)) > 1e-5:
        raise ValueError('The conversion exceeds its angular error tolerance')
    return dict(name='robomocap_' + side, size=[width, height], image_center=[cx, cy],
                imageCircleRadius=float(min(width, height) / 2), affine=[fx / fy, 0, 0],
                polynomialC2W=inverse.tolist(), polynomialW2C=projection.coef.tolist(),
                input_adapter=dict(scale=1, offset=[0, 0]),
                official_opencv_fisheye_K=[[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
                official_opencv_fisheye_D=distortion.reshape(4, 1).tolist(),
                official_opencv_fisheye_size=[width, height],
                ray_fit_max_error_deg=float(np.rad2deg(np.max(np.abs(fitted_angle - theta)))))


def decode_window(session, eyes, evidence, images):
    images.mkdir(parents=True, exist_ok=False)
    for side, eye in zip(SIDES, eyes):
        intrinsics = eye['intrinsics']
        shape = (intrinsics['height'], intrinsics['width'])
        source = cv2.VideoCapture(str(session / 'videos' / f'head_{side}_eye.mp4'))
        try:
            if not source.isOpened():
                raise OSError(f'Could not open the {side} video')
            current = -1
            for row in evidence['pairs']:
                expected = row[side + '_frame']
                while current < expected:
                    ok, image = source.read()
                    if not ok or image.shape[:2] != shape:
                        raise OSError(f'Could not decode {side} frame {expected}')
                    current += 1
                if not cv2.imwrite(str(images / f"{row['pair']}_{side}.png"), image):
                    raise OSError(f'Could not save {side} frame {expected}')
        finally:
            source.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sample', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--decode', action='store_true')
    parser.add_argument('--camera-files', action='store_true')
    args = parser.parse_args()
    session, eyes, evidence = window(args.sample)
    if args.decode:
        decode_window(session, eyes, evidence, args.output.parent / 'images')
    if args.camera_files:
        for eye, side in zip(eyes, SIDES):
            path = args.output.parent / f'camera_{side}.json'
            with path.open('x', encoding='utf-8') as destination:
                json.dump(camera_json(eye, side), destination, indent=2, allow_nan=False)
                destination.write('\n')
    with args.output.open('x', encoding='utf-8') as destination:
        json.dump(evidence, destination, ensure_ascii=False, indent=2, allow_nan=False)
        destination.write('\n')


if __name__ == '__main__':
    main()
