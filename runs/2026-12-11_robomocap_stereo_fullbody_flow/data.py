"""Attach time-synchronized camera geometry to the frozen full-body training windows."""
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from egosmplx_pipeline.io import read, sha, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
PREVIOUS = ROOT / 'outputs/robomocap_fullbody_flow_20261211'
sys.path.insert(0, str(RUN.parent / '2026-12-11_robomocap_fullbody_flow'))
import model as prior
from train import ARCHIVE, load_rest


SIDES = ('left', 'right')
EXTRA = 2 * 22 * 4 + 6


def subject_rest(motion):
    gender = motion['gender'].item()
    if isinstance(gender, bytes):
        gender = gender.decode()
    weights = ROOT.parent / 'EgoSMPLX/common/utils/human_model_files/smplx' / f'SMPLX_{gender.upper()}.npz'
    beta = motion['betas'].reshape(-1)
    with np.load(weights, allow_pickle=False) as model:
        template = model['v_template'] + model['shapedirs'][..., :len(beta)] @ beta
        rest = (model['J_regressor'] @ template)[:22].astype(float)
    valid = motion['valid'][::4]
    assert np.max(np.linalg.norm(rest[0] + motion['transl'][::4][valid] - motion['pelvis'][::4][valid], axis=-1)) < .002
    return rest


def load_cameras(source, calibration, motion_t):
    eyes = [], [], [], [], [], [], []
    with np.load(source / 'cameras/poses.npz', allow_pickle=False) as data:
        for eye in SIDES:
            t = data[f't_{eye}_eye']
            poses = data[f'T_world_{eye}_eye'].astype(float)
            valid = data[f'valid_{eye}_eye'] & np.isfinite(poses).all(axis=(1, 2))
            assert np.all(np.diff(t) > 0)
            # Interpolate the two physical cameras to the same motion clock.
            good = np.flatnonzero(valid)
            fitted = motion_t.clip(t[good[0]], t[good[-1]])
            rot = Slerp(t[good], Rotation.from_matrix(poses[good, :3, :3]))(fitted).as_matrix()
            pos = np.column_stack([np.interp(fitted, t[good], poses[good, j, 3]) for j in range(3)])
            r = np.searchsorted(t, fitted, side='right').clip(1, len(t) - 1)
            accepted = valid[r - 1] & valid[r] & ((t[r] - t[r - 1]) <= .052) & (motion_t == fitted)
            camera = calibration[eye + '_eye']
            raw = camera['intrinsics']
            intr = [raw[k] for k in ('fx', 'fy', 'cx', 'cy')]
            for group, value in zip(eyes, (rot, pos, accepted, intr, camera['distortion_coeffs'],
                                           [raw['width'], raw['height']], t)):
                group.append(value)
    return tuple(np.stack(values, axis=1 if i < 3 else 0)
                 for i, values in enumerate(eyes[:-1])), eyes[-1]


def k_matrix(intr):
    fx, fy, cx, cy = intr
    return np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])


def image_points(points, rot, center, intr, distortion, sizes, camera_ok):
    xy = np.zeros((len(points), 2, 22, 2), np.float32)
    valid = np.zeros(xy.shape[:-1], bool)
    for j in range(2):
        xyz = (points - center[:, j, None]) @ rot[:, j]
        positive = (xyz[..., 2] > .08) & camera_ok[:, j, None]
        projected = cv2.fisheye.projectPoints(xyz[positive].reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                                             k_matrix(intr[j]), distortion[j].reshape(-1))[0].reshape(-1, 2)
        xy[:, j][positive] = projected
        valid[:, j] = positive & ((xy[:, j] >= 0) & (xy[:, j] < sizes[j])).all(axis=-1)
    return xy, valid


def features(pixels, observed, matrices, centers, intr, dist, pelvis):
    """Express each calibrated ray and camera center in the canonical window frame."""
    rays = np.zeros((*pixels.shape[:-1], 3), np.float32)
    for eye in range(2):
        active = observed[:, eye]
        xy = pixels[:, eye][active].astype(float)
        if not len(xy):
            continue
        # Clip tangent values near the visibility limit before normalizing.
        flat = cv2.fisheye.undistortPoints(xy.reshape(-1, 1, 2), k_matrix(intr[eye]),
                                           dist[eye].reshape(-1)).reshape(-1, 2)
        flat = np.nan_to_num(flat, nan=0.).clip(-16., 16.)
        optical = np.column_stack((flat, np.ones(len(flat))))
        optical /= np.linalg.norm(optical, axis=-1, keepdims=True)
        frame_ids = np.where(active)[0]
        rays[:, eye][active] = np.einsum('nij,nj->ni', matrices[frame_ids, eye], optical)
    known = np.concatenate((rays, observed[..., None]), axis=-1).reshape(len(pixels), -1)
    cameras = ((centers - pelvis[:, None]) / 1.0).reshape(len(pixels), 6)
    return np.concatenate((known, cameras), axis=-1).astype(np.float32)


def inject_real(detector, clocks, actual_t, pixels, visible, ids):
    measured = np.zeros_like(visible)
    for eye, side in enumerate(SIDES):
        for key, value in detector.get(side, {}).items():
            i = int(key)
            t = clocks[eye][i]
            j = int(np.argmin(np.abs(actual_t - t)))
            if abs(actual_t[j] - t) > .014:
                continue
            ok = np.asarray(value['valid'], dtype=bool) & visible[j, eye, ids]
            pixels[j, eye, ids[ok]] = np.asarray(value['xy'], dtype=float)[ok]
            measured[j, eye, ids[ok]] = True
    return measured


def sequence(row, detection):
    source = ARCHIVE / 'data' / row['session']
    plan = next(x for x in read(ARCHIVE / 'acquisition_plan.json')['sessions'] if x['path'] == row['session'])
    path = source / 'motions/smplx.npz'
    assert sha(path) == row['motion_sha256']
    with np.load(path, allow_pickle=False) as d:
        t, valid = d['t'][::4], d['valid'][::4]
        rotvec = np.concatenate((d['global_orient'][::4, None], d['body_pose'][::4, :19]), axis=1)
        pelvis = d['pelvis'][::4]
        rest = subject_rest(d)
    valid &= np.isfinite(rotvec).all((1, 2)) & np.isfinite(pelvis).all(1)
    gaps = (np.abs(np.diff(t) - 1/30) < .004) & valid[:-1] & valid[1:]
    starts = np.flatnonzero(np.convolve(gaps, np.ones(prior.WINDOW - 1, dtype=int), mode='valid')
                            == prior.WINDOW - 1)[::row['sample_stride']]
    assert len(starts) == row['windows']
    _, parents = load_rest()
    # The wrists are leaf centers; their independent articulation is unnecessary for FK.
    xyz = prior.joint_track(prior.matrix(rotvec), pelvis, rest, parents)
    calib_path = ARCHIVE / 'data/calibration' / plan['device'] / 'camera_calibration_server.json'
    calibration = read(calib_path)['cameras']
    (camera_rot, camera_pos, camera_valid, intr, distortion, size), clocks = load_cameras(source, calibration, t)
    ideal, visible = image_points(xyz, camera_rot, camera_pos, intr, distortion, size, camera_valid)
    observed_pixels = ideal.copy()
    measured = inject_real(detection['sessions'].get(row['session'], {}), clocks, t,
                           observed_pixels, visible, np.array(detection['native_ids']))
    return (t, rotvec, pelvis, rest, starts, camera_rot, camera_pos, intr, distortion,
            ideal, visible, observed_pixels, measured, parents, sha(calib_path),
            sha(source / 'cameras/poses.npz'))


def prepare(out, detections):
    cv2.setNumThreads(1)
    previous = read(PREVIOUS / 'dataset.json')
    det = read(detections)
    assert det['exit_status'] == 0
    rng = np.random.default_rng(prior.SEED)
    image_rng = np.random.default_rng(prior.SEED + 5)
    neutral, _ = load_rest()
    tracks = {split: [] for split in ('train', 'val', 'test')}
    seen = {split: 0 for split in tracks}
    sources = []
    base_path = PREVIOUS / 'windows.npz'
    assert sha(base_path) == previous['windows_sha256']
    with np.load(base_path, allow_pickle=False) as data:
        base = {s: [data[f'{s}_{name}'] for name in ('context', 'target', 'mask')] for s in tracks}
    for row in previous['sessions']:
        (_, rotvec, pelvis, rest, starts, rc, cc, intr, dist, ideal, visible,
         actual, measured, parents, calib_hash, camera_hash) = sequence(row, det)
        split = row['split']
        counter, sensor = 0, 0
        for i in starts:
            k = slice(i, i + prior.WINDOW)
            context, target, mask = prior.dataset_example(rotvec[k], pelvis[k], neutral, parents, rng)
            index = seen[split]
            reference = base[split]
            np.testing.assert_allclose(context, reference[0][index], atol=4e-6, rtol=0)
            np.testing.assert_allclose(target, reference[1][index], atol=4e-6, rtol=0)
            assert np.array_equal(mask, reference[2][index])
            seen[split] += 1
            heading = prior.local_coordinate(prior.matrix(rotvec[k, 0]))
            camera_rot = heading.T @ rc[k]
            camera_pos = (cc[k] - pelvis[i]) @ heading
            noisy = ideal[k] + image_rng.normal(0., 3.5, ideal[k].shape)
            natural = measured[k]
            noisy[natural] = actual[k][natural]
            known = visible[k].copy()
            known &= (image_rng.random(size=known.shape) > .07) | natural
            if image_rng.random() < .45:
                start = int(image_rng.integers(0, prior.WINDOW - 7))
                known[start:start + 8, int(image_rng.integers(2))] = False
            pelvis_hint = context[:, prior.ROTATIONS * 6:prior.ROTATIONS * 6 + 3] * prior.METRES_PER_UNIT
            extra = features(noisy, known, camera_rot, camera_pos, intr, dist, pelvis_hint)
            loss_xy = ideal[k].copy()
            loss_xy[natural] = actual[k][natural]
            loss_weight = visible[k].astype(np.float32)
            loss_weight[natural] *= .35
            to32 = lambda x: np.asarray(x, dtype=np.float32)
            tracks[split].append(tuple(map(to32, (extra, camera_rot, camera_pos, intr, dist, rest,
                                                 loss_xy, loss_weight, ideal[k], visible[k]))))
            counter += int(natural.sum())
            sensor += int(visible[k].sum())
        sources.append(dict(session=row['session'], camera_sha256=camera_hash, calibration_sha256=calib_hash,
                            split=split, windows=len(starts), valid_eye_points=sensor,
                            real_detector_eye_points=counter))
        print(row['session'], len(starts), counter, flush=True)
    assert seen == previous['windows']
    packed = {f'{split}_{key}': np.stack(x) for split, items in tracks.items()
              for key, x in zip(('extra', 'cam_rot', 'cam_pos', 'intr', 'dist', 'rest', 'loss_xy',
                                 'loss_weight', 'ideal', 'visible'), zip(*items))}
    geo_path = out / 'stereo_windows.npz'
    np.savez(geo_path, **packed)
    write(out / 'dataset.json', dict(exit_status=0, windows=seen, participants=previous['participants'],
          prior_dataset_sha256=sha(PREVIOUS / 'dataset.json'), prior_windows_sha256=sha(base_path),
          stereo_windows_sha256=sha(geo_path), detector_observation_sha256=sha(detections),
          detector_image_count=det['eye_images'], detector_weights_sha256=det['checkpoint_sha256'],
          sources=sources))
