"""Apply the archived 45 ms and 60 ms SO(3) filters to the v10h motion."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import torch

from egosmplx_pipeline.golden_d_views import render_floor_views
from egosmplx_pipeline.io import read, sha, write


def previous_method(root):
    path = root / 'runs/2026-12-03_video003_v9h_standing_rerender/rerender.py'
    spec = importlib.util.spec_from_file_location('archived_smoother', str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return path, module


def rms_acceleration(points, times):
    dt = np.diff(times)
    velocity = np.diff(points, axis=0) / dt[:, None, None]
    acceleration = np.diff(velocity, axis=0) / ((dt[1:] + dt[:-1]) / 2)[:, None, None]
    return float(np.sqrt(np.mean(np.sum(acceleration**2, axis=2))))


def in_world_relative_to_hips(points, names, camera_to_world):
    center = points[:, [names.index('L_Hip'), names.index('R_Hip')], :].mean(axis=1)
    return np.einsum('fij,fkj->fki', camera_to_world[:, :3, :3], points - center[:, None, :])


def join_views(official, rendered, frame, time):
    board = np.full((476, 1920, 3), 27, dtype=np.uint8)
    board[61:398, 21:621] = cv2.resize(official, (600, 337), interpolation=cv2.INTER_AREA)
    assert rendered.shape == (1164, 860, 3)
    for left, row in zip((660, 1299), np.split(rendered, 2, axis=0)):
        board[38:444, left:left + 600] = cv2.resize(row, (600, 406), interpolation=cv2.INTER_AREA)
    board[40:444, 639:641] = 73
    board[40:444, 1278:1280] = 73
    cv2.putText(board, 'Official RGB  |  Left eye', (22, 32), cv2.FONT_HERSHEY_SIMPLEX,
                .78, (244, 244, 244), 1, cv2.LINE_AA)
    cv2.putText(board, 'RoboMoCap (Deshmukh et al.)  |  CC BY 4.0', (22, 430),
                cv2.FONT_HERSHEY_SIMPLEX, .56, (205, 205, 205), 1, cv2.LINE_AA)
    cv2.putText(board, f'Source frame {frame:04d}  |  Mocap time {time:.3f} s', (660, 466),
                cv2.FONT_HERSHEY_SIMPLEX, .56, (205, 205, 205), 1, cv2.LINE_AA)
    return board


def score(root, source, names, window, raw, smooth):
    from score_window import JOINTS, align, knee_angles, references

    data = read(source / 'comparison.json')
    session = source / read(source / 'window.json')['session']
    joints, valid, _, _, reference_meta = references(root, session, window, [JOINTS[name] for name in names])
    assert valid.all()
    target = joints[0]
    times = np.array([row['t_s'] for row in window])
    with np.load(session / 'cameras/poses.npz', allow_pickle=False) as cameras:
        transforms = cameras['T_world_left_eye'][[row['left_frame'] for row in window]].astype(float)
    evidence = dict(rows=[dict(frame=row['left_frame'], t_s=row['t_s']) for row in window],
                    joint_names=names, previous_comparison_sha256=sha(source / 'comparison.json'),
                    reference_acceleration_rms_m_s2=rms_acceleration(in_world_relative_to_hips(target, names, transforms), times),
                    **reference_meta)
    for label, estimate in [('raw', raw), ('smoothed', smooth)]:
        errors = 1000 * np.linalg.norm(estimate - target, axis=2)
        pa = 1000 * np.array([np.linalg.norm(align(a, b) - b, axis=1) for a, b in zip(estimate, target)])
        knee = [{side: abs(a[side]-b[side]) for side in ('L', 'R')}
                for a, b in zip(map(lambda x: knee_angles(x, names), estimate),
                                map(lambda x: knee_angles(x, names), target))]
        evidence[label] = dict(mpjpe_mm=float(errors.mean()), pa_mpjpe_mm=float(pa.mean()),
                               knee_angle_mae_deg={side: float(np.mean([row[side] for row in knee])) for side in ('L', 'R')},
                               acceleration_rms_m_s2=rms_acceleration(in_world_relative_to_hips(estimate, names, transforms), times),
                               joint_mpjpe_mm=dict(zip(names, errors.mean(axis=0).tolist())))
        for i, row in enumerate(evidence['rows']):
            row[label] = dict(mpjpe_mm=float(errors[i].mean()), pa_mpjpe_mm=float(pa[i].mean()), knee_error_deg=knee[i])
    for metric in ('mpjpe_mm', 'pa_mpjpe_mm'):
        np.testing.assert_allclose([row['raw'][metric] for row in evidence['rows']],
                                   [row[metric] for row in data['rows']], atol=1e-4, rtol=0)
    return evidence


def run(root, source, out):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    sys.path.insert(0, str(source))
    path, prior = previous_method(root)
    old = prior.torso.old
    src = prior.src
    config = read(root / 'outputs/initialization_ablation_20261109/model_paths.json')
    bins = Path(config['body_python']).parent
    model, _ = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face, np.int32)
    common = src.v3.prev.ref.common
    indices = np.asarray(common.NATIVE_IDS)[common.OBS]
    names = [common.NAMES[i] for i in common.OBS]
    poses_path = out / 'verified_poses.npz'
    with np.load(poses_path, allow_pickle=False) as track:
        pose, global0, betas, times, frames, heading_delta, digest = [track[field] for field in (
            'pose', 'global0', 'betas', 'times', 'frames', 'heading_delta', 'pose_sha256')]
    window = read(source / 'window.json')['pairs']
    assert frames.tolist() == [row['left_frame'] for row in window] == list(range(149,239))
    assert np.array_equal(times, [row['t_s'] for row in window]) and np.all(np.diff(times) > 0)
    prior_score = read(source / 'comparison.json')
    assert [hashlib.sha256(item.tobytes()).hexdigest() for item in pose] == digest.tolist()
    assert digest.tolist() == [row['pose_sha256'] for row in prior_score['rows']]
    assert old.SIGMA == .045
    roots = old.model_rot(pose[:, 21]) @ old.model_rot(global0.reshape(len(frames), 3))
    heading = old.model_rot(heading_delta) @ old.model_rot(global0.reshape(len(frames), 3))
    means = layer.pose_mean.numpy().reshape(-1, 3)[25:]
    parents = layer.parents.numpy()
    initial, initial_root, _, _, _ = old.smooth_poses(pose, roots, heading, parents, means, old.time_weights(times))
    stage1_root = old.model_rot(initial_root)
    smoothed, smooth_root = prior.post_filter(initial, stage1_root, stage1_root, parents, means, times, .060)
    smooth_global0 = old.rotvec(smooth_root)
    with (out / 'smoothed_poses.npz').open('xb') as stream:
        np.savez_compressed(stream, pose=smoothed, global0=smooth_global0, betas=betas, frames=frames, times=times)

    video = out / 'robomocap-v10h-temporal-comparison.mp4'
    part = out / 'robomocap-v10h-temporal-comparison.part.mp4'
    still = out / 'robomocap-v10h-temporal-comparison.jpg'
    cmd = [str(bins/'ffmpeg'), '-nostdin', '-hide_banner', '-loglevel', 'error', '-n',
           '-f', 'rawvideo', '-pixel_format', 'bgr24', '-video_size', '1920x476', '-framerate', '30',
           '-i', 'pipe:0', '-an', '-c:v', 'libopenh264', '-b:v', '9M', '-maxrate', '12M',
           '-threads', '4', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(part)]
    raw_joints, filtered_joints = [], []
    source_images = read(source / 'evidence/inputs.json')['cases']
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for i, row in enumerate(window):
            v0, j0 = src.mesh(layer, pose[i], dict(betas=betas[i], global0=global0[i]))
            v1, j1 = src.mesh(layer, smoothed[i], dict(betas=betas[i], global0=smooth_global0[i]))
            raw_joints.append(j0[indices])
            filtered_joints.append(j1[indices])
            rendered = render_floor_views({'Raw v10h': v0, 'Smoothed v10h': v1}, faces, heading[i])
            raw_path = source / 'images' / (row['pair'] + '_left.png')
            assert sha(raw_path) == source_images[row['pair']]['images'][0]
            official = cv2.imread(str(raw_path))
            assert official is not None and official.shape == (1080, 1920, 3)
            video_frame = join_views(official, rendered, frames[i], times[i])
            encoder.stdin.write(video_frame.tobytes())
            if frames[i] == 216:
                assert cv2.imwrite(str(still), video_frame, [cv2.IMWRITE_JPEG_QUALITY, 93])
        encoder.stdin.close()
        if encoder.wait():
            raise OSError('FFmpeg could not encode the comparison')
    if video.exists():
        raise FileExistsError(video)
    part.rename(video)
    probe = subprocess.check_output([str(bins/'ffprobe'), '-v', 'error', '-count_frames', '-select_streams',
                                     'v:0', '-show_streams', '-of', 'json', str(video)])
    stream = json.loads(probe)['streams'][0]
    assert int(stream['nb_read_frames']) == 90 and stream['avg_frame_rate'] == '30/1'
    assert stream['codec_name'] == 'h264' and abs(float(stream['duration']) - 3.0) < 1e-5
    evidence = score(root, source, names, window, np.asarray(raw_joints), np.asarray(filtered_joints))
    evidence.update(video=dict(frames=90, fps=30, seconds=float(stream['duration']),
                               size=[stream['width'], stream['height']], bytes=video.stat().st_size, sha256=sha(video)),
                    preview=dict(frame=216, sha256=sha(still)),
                    smoothing=dict(sigma_ms=[45, 60], endpoints='renormalize within clip',
                                   archive_sha256={str(path.relative_to(root)): sha(path),
                                                   str(Path(old.__file__).relative_to(root)): sha(old.__file__)},
                                   verified_raw_poses=90, raw_track_sha256=sha(poses_path)))
    write(out / 'smoothing_results.json', evidence)
    print({key: evidence[key] for key in ('raw','smoothed','reference_acceleration_rms_m_s2')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repository', 'source', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.repository, args.source, args.output)
