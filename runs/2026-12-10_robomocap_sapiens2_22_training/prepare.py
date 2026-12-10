"""Prepare participant-disjoint stereo detections from timed, calibrated RoboMoCap clips."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import importlib.util
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from egosmplx_pipeline.io import read, sha, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
PLAN = RUN / 'evidence/acquisition_plan.json'
PREFLIGHT = ROOT / 'runs/2026-12-10_robomocap_sapiens2_22_preflight/labels.py'
MODELS = ROOT.parent / 'EgoSMPLX/common/utils/human_model_files/smplx'
EYES = ('left', 'right')
FRAME_SYNC_MAX_S = .010
BODY_SYNC_MAX_S = .0042


def projector():
    spec = importlib.util.spec_from_file_location('sapiens22_labels', PREFLIGHT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.project_targets


def nearest(clock, queries):
    right = np.searchsorted(clock, queries).clip(0, len(clock) - 1)
    left = (right - 1).clip(0)
    return np.where(abs(clock[left] - queries) <= abs(clock[right] - queries), left, right)


def eye_camera(raw):
    k = raw['intrinsics']
    assert raw['distortion_model'] == 'equidistant'
    assert len(raw['distortion_coeffs']) == 4
    return dict(size=[k['width'], k['height']],
                official_opencv_fisheye_K=[[k['fx'], 0., k['cx']], [0., k['fy'], k['cy']], [0., 0., 1.]],
                official_opencv_fisheye_D=raw['distortion_coeffs'])


def reconstruct(motion, indices):
    gender = motion['gender'].item()
    if isinstance(gender, bytes):
        gender = gender.decode('ascii')
    beta = motion['betas'].reshape(-1)
    with np.load(MODELS / f'SMPLX_{gender.upper()}.npz', allow_pickle=False) as source:
        template = source['v_template'] + source['shapedirs'][..., :len(beta)] @ beta
        rest = (source['J_regressor'] @ template)[:22].astype(float)
        parents = source['kintree_table'][0, :22].astype(int)
    angles = motion['body_pose'][indices].reshape(-1, 3)
    local = Rotation.from_rotvec(angles).as_matrix().reshape(-1, 21, 3, 3)
    rotations = [Rotation.from_rotvec(motion['global_orient'][indices]).as_matrix()]
    joints = [rest[0] + motion['transl'][indices]]
    for i, parent in enumerate(parents[1:], 1):
        joints.append(joints[parent] + rotations[parent] @ (rest[i] - rest[parent]))
        rotations.append(rotations[parent] @ local[:, i - 1])
    error = np.linalg.norm(joints[0] - motion['pelvis'][indices], axis=-1)
    assert np.isfinite(error).all() and error.max() < .002
    return np.stack(joints, axis=1), float(1000 * error.max())


def annotations(source, calibration, project):
    with np.load(source / 'videos/frame_timestamps.npz', allow_pickle=False) as ticks:
        clocks = [ticks[f'head_{eye}_eye_t'] for eye in EYES]
    for time in clocks:
        assert np.isfinite(time).all() and (np.diff(time) > 0).all()
    left = np.arange(len(clocks[0]))
    right = nearest(clocks[1], clocks[0])
    keep = np.abs(clocks[0] - clocks[1][right]) <= FRAME_SYNC_MAX_S
    pair_frames = np.stack((left[keep], right[keep]))
    assert (np.diff(pair_frames, axis=1) > 0).all()
    motions, transforms, sync = [], [], []
    motion = np.load(source / 'motions/smplx.npz', allow_pickle=False)
    with motion, np.load(source / 'cameras/poses.npz', allow_pickle=False) as camera:
        count = pair_frames.shape[1]
        valid = np.ones(count, dtype=bool)
        for ticks, eye, ids in zip(clocks, EYES, pair_frames):
            time = ticks[ids]
            t_camera = camera[f't_{eye}_eye'][ids]
            ids_motion = nearest(motion['t'], time)
            delta = abs(motion['t'][ids_motion] - time)
            valid &= np.isclose(t_camera, time, rtol=0., atol=1e-6)
            valid &= camera[f'valid_{eye}_eye'][ids] & motion['valid'][ids_motion] & (delta <= BODY_SYNC_MAX_S)
            motions.append(ids_motion)
            transforms.append(camera[f'T_world_{eye}_eye'][ids])
            sync.append(delta)
        unique, rebuild = np.unique(np.asarray(motions)[:, valid], return_inverse=True)
        joints, pelvis_residual = reconstruct(motion, unique)
    views = []
    for eye, j, t in zip(EYES, joints[rebuild].reshape(2, -1, 22, 3), transforms):
        cam = np.linalg.inv(t[valid].astype(float))
        xyz = j @ cam[:, :3, :3].transpose(0, 2, 1) + cam[:, None, :3, 3]
        points, weights, _ = project(xyz, eye_camera(calibration[f'{eye}_eye']))
        views.append((points, weights))
    enough = views[0][1].any(axis=1) & views[1][1].any(axis=1)
    return (pair_frames[:, valid][:, enough].T,
            np.stack([item[0] for item in views], axis=1)[enough],
            np.stack([item[1] for item in views], axis=1)[enough],
            dict(pelvis_residual_max_mm=pelvis_residual,
                 max_body_sync_ms=float(1000 * np.asarray(sync)[:, valid].max())))


def sampling(weights, count, train):
    assert len(weights) >= count
    chosen = []
    for block in np.array_split(np.arange(len(weights)), count):
        center = (len(block) - 1) / 2.
        distance = abs(np.arange(len(block)) - center)
        if train:
            head = weights[block, :, 15].sum(axis=1)
            torso = weights[block][:, :, [0, 9, 12, 13, 14]].sum(axis=(1, 2))
            index = np.lexsort((distance, -torso, -head))[0]
        else:
            index = int(np.argmin(distance))
        chosen.append(block[index])
    return np.asarray(chosen)


def extract(source, eye, indexes, files, size):
    capture = cv2.VideoCapture(str(source / 'videos' / f'head_{eye}_eye.mp4'))
    assert capture.isOpened()
    cursor = -1
    try:
        for goal, destination in zip(indexes, files):
            if destination.is_file():
                continue
            while cursor < goal - 1:
                assert capture.grab(), f'Cannot reach frame {goal}'
                cursor += 1
            assert cursor < goal and capture.grab()
            ok, image = capture.retrieve()
            cursor = goal
            assert ok and image.shape[:2] == (size[1], size[0])
            ok, payload = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 96])
            assert ok
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open('xb') as stream:
                stream.write(payload.tobytes())
    finally:
        capture.release()


def prepare_session(out, row, project):
    source = out / 'data' / row['path']
    assert read(source / 'meta.json')['device_ids']['main'] == row['device']
    calibration = read(out / 'data/calibration' / row['device'] / 'camera_calibration_server.json')['cameras']
    frames, points, weights, health = annotations(source, calibration, project)
    selection = sampling(weights, row['pairs'], row['split'] == 'train')
    all_paths = []
    for i, eye in enumerate(EYES):
        paths = [out / 'rgb' / row['path'] / f'{n:06d}_{eye}.jpg' for n in frames[selection, i]]
        extract(source, eye, frames[selection, i], paths, eye_camera(calibration[f'{eye}_eye'])['size'])
        all_paths.append(paths)
    images = [str(v.relative_to(out)) for pair in zip(*all_paths) for v in pair]
    info = dict(path=row['path'], split=row['split'], participant=row['participant'], candidate_pairs=len(frames),
                selected_pairs=len(selection), head_valid_per_eye=weights[selection, :, 15].sum(axis=0).tolist(),
                **health)
    return dict(images=images, xy=points[selection].reshape(-1, 22, 2),
                valid=weights[selection].reshape(-1, 22), split=[row['split']] * len(images),
                participant=[row['participant']] * len(images), eye=list(EYES) * len(selection),
                session=[row['path']] * len(images)), info


def prepare_cached(out, row, project):
    prefix = out / 'prepared_sessions' / row['path']
    prefix.mkdir(parents=True, exist_ok=True)
    with (prefix / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path, receipt = prefix / 'samples.npz', prefix / 'manifest.json'
        if receipt.is_file():
            info = read(receipt)
            assert info['source_sha256'] == sha(Path(__file__)) and info['data_sha256'] == sha(path)
            with np.load(path, allow_pickle=False) as data:
                return {k: data[k] for k in data.files}, info['session']
        data, evidence = prepare_session(out, row, project)
        if path.exists():
            # Recover a previous incomplete cache transaction.
            path.unlink()
        with path.open('xb') as handle:
            np.savez_compressed(handle, **data)
        write(receipt, dict(source_sha256=sha(Path(__file__)), data_sha256=sha(path), session=evidence))
        return data, evidence


def main(out, ready_only):
    cv2.setNumThreads(1)
    plan = read(PLAN)
    if ready_only:
        rows = [r for r in plan['sessions'] if all((out / 'data' / a['path']).is_file() for a in r['assets'])
                and (out / 'data/calibration' / r['device'] / 'camera_calibration_server.json').is_file()]
    else:
        download = read(out / 'download.json')
        assert download['exit_status'] == 0 and download['verified_bytes'] == plan['download_bytes']
        rows = plan['sessions']
    project = projector()
    items, receipt = [], []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for sample, evidence in pool.map(lambda r: prepare_cached(out, r, project), rows):
            items.append(sample)
            receipt.append(evidence)
            print(f"{evidence['split']} {evidence['path']}: {evidence['selected_pairs']} pairs, "
                  f"Head {evidence['head_valid_per_eye']}", flush=True)
    if ready_only:
        return
    data = {key: np.concatenate([item[key] for item in items]) for key in items[0]}
    counts = {split: int(np.count_nonzero(data['split'] == split)) for split in plan['pairs_per_split']}
    assert counts == {k: 2 * v for k, v in plan['pairs_per_split'].items()}
    people = [set(data['participant'][data['split'] == split]) for split in counts]
    assert len(set.union(*people)) == sum(map(len, people))
    path = out / 'samples.npz'
    with path.open('xb') as f:
        np.savez_compressed(f, **data)
    write(out / 'preparation.json', dict(exit_status=0, images=counts, dataset_sha256=sha(path),
                                       mask_counts={k: data['valid'][data['split'] == k].sum(axis=0).tolist()
                                                    for k in counts}, sessions=receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--ready-only', action='store_true')
    args = parser.parse_args()
    args.out.resolve().relative_to(ROOT / 'outputs')
    main(args.out.resolve(), args.ready_only)
