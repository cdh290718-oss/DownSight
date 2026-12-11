"""Find and render a synchronized three-second RoboMoCap reference clip."""
import argparse
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import smplx
import torch

from egosmplx_pipeline import golden_d_views as display
from egosmplx_pipeline.io import read, sha, write

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUTPUTS = ROOT / 'outputs'
CANDIDATES = (
    ('robomocap_sapiens2_22_20k_diverse_20261211', 'dynamic_recovery/DR03/session_003', 'lateral_recovery'),
    ('robomocap_sapiens2_22_training_20261210', 'locomotion_posture_dynamics/D03/session_013', 'squat'),
    ('robomocap_sapiens2_22_20k_diverse_20261211', 'locomotion_primitives/P35/session_022', 'march_in_place'),
)
EYES = ('left', 'right')
FRAMES = 90


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def nearest_indices(clock, query):
    right = np.minimum(np.searchsorted(clock, query), len(clock) - 1)
    left = np.maximum(right - 1, 0)
    return np.where(np.abs(clock[left] - query) <= np.abs(clock[right] - query), left, right)


def choose_window(session, action):
    paths = {k: session / f for k, f in (
        ('left', 'videos/head_left_eye.mp4'), ('right', 'videos/head_right_eye.mp4'),
        ('times', 'videos/frame_timestamps.npz'), ('motion', 'motions/smplx.npz'),
        ('cameras', 'cameras/poses.npz'), ('meta', 'meta.json'),
    )}
    if not all(p.is_file() for p in paths.values()):
        return None
    meta = read(paths['meta'])
    assert 'Z-up metres' in meta['smplx']['frame']
    device = meta['device_ids']['main']
    calibration = next((p for base, _, _ in CANDIDATES
                        for p in [OUTPUTS / base / 'data/calibration' / device / 'camera_calibration_server.json']
                        if p.is_file()), None)
    if calibration is not None:
        paths['calibration'] = calibration
    with np.load(paths['times'], allow_pickle=False) as times, np.load(paths['cameras'], allow_pickle=False) as cam, \
         np.load(paths['motion'], allow_pickle=False) as motion:
        left, right = (times[f'head_{e}_eye_t'] for e in EYES)
        assert (np.diff(left) > 0).all() and (np.diff(right) > 0).all()
        for eye, clock in zip(EYES, (left, right)):
            assert np.allclose(cam[f't_{eye}_eye'], clock, atol=1e-6, rtol=0)
        pairing = nearest_indices(right, left)
        ref_times = motion['t']
        ref_valid = motion['valid'].astype(bool)
        refs = [nearest_indices(ref_times, t) for t in (left, right[pairing])]
        alignment = np.maximum(np.abs(ref_times[refs[0]] - left), np.abs(ref_times[refs[1]] - right[pairing]))
        stereo = np.abs(left - right[pairing])
        valid = cam['valid_left_eye'] & cam['valid_right_eye'][pairing]
        valid &= ref_valid[refs[0]] & ref_valid[refs[1]] & (alignment <= .0042) & (stereo <= .010)
        pelvis = motion['pelvis'][refs[0]].astype(float)
        pose = motion['body_pose'][refs[0]].reshape(len(left), 21, 3)
        best = None
        for i in range(0, len(left) - FRAMES + 1, 5):
            sl = slice(i, i + FRAMES)
            local_t, stereo_ids = left[sl], pairing[sl]
            end = left[i + FRAMES] if i + FRAMES < len(left) else local_t[-1] + np.median(np.diff(local_t))
            duration = float(end - local_t[0])
            if (not valid[sl].all() or not np.all(np.diff(stereo_ids) == 1)
                    or np.diff(local_t).max() > .05 or not 2.95 <= duration <= 3.05):
                continue
            lower = pose[sl, [0, 1, 3, 4]]
            body = pelvis[sl]
            step = np.linalg.norm(np.diff(body, axis=0), axis=1)
            if not np.isfinite(lower).all() or not np.isfinite(step).all() or step.max() > .12:
                continue
            motion_span = float(np.linalg.norm(np.ptp(lower, axis=0)))
            excursion = float(np.linalg.norm(np.ptp(body[:, :2], axis=0)))
            rank = motion_span / (1 + .5 * excursion)
            if best is None or rank > best[0]:
                best = (rank, dict(
                    action=action, session=meta['release']['release_path'], first_left_frame=i,
                    last_left_frame=i+FRAMES-1, frames=FRAMES, left_frames=list(range(i, i+FRAMES)),
                    right_frames=stereo_ids.tolist(), official_motion_indices=refs[0][sl].tolist(),
                    mocap_start_s=float(local_t[0]), mocap_end_s=float(end), duration_s=duration,
                    frame_times_s=local_t.tolist(), max_stereo_skew_ms=float(stereo[sl].max()*1000),
                    max_motion_skew_ms=float(alignment[sl].max()*1000),
                    horizontal_pelvis_span_m=excursion, lower_body_rotation_span_rad=motion_span,
                    calibration_available=calibration is not None,
                ))
        return None if best is None else (best[1], paths)


def verify_decode(path, indices):
    cap = cv2.VideoCapture(str(path))
    try:
        assert cap.isOpened()
        assert cap.set(cv2.CAP_PROP_POS_FRAMES, indices[0])
        assert int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == indices[0]
        for expected in indices:
            ok, frame = cap.read()
            assert ok and frame.size
            assert int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == expected + 1
    finally:
        cap.release()


def render(out, clip, paths):
    keys = ('global_orient', 'body_pose', 'left_hand_pose', 'right_hand_pose')
    ids = clip['official_motion_indices']
    with np.load(paths['motion'], allow_pickle=False) as motion:
        params = {k: motion[k][ids].reshape(FRAMES, -1).astype(np.float32) for k in keys}
        pelvis = motion['pelvis'][ids].astype(np.float32)
    weights = ROOT.parent / 'EgoSMPLX/common/utils/human_model_files/smplx/SMPLX_NEUTRAL.npz'
    layer = smplx.SMPLX(str(weights), gender='neutral', num_betas=10,
                        use_pca=False, flat_hand_mean=True).eval()
    params['transl'] = pelvis - (layer.J_regressor @ layer.v_template)[0].numpy()
    for k, n in (('betas', 10), ('jaw_pose', 3), ('leye_pose', 3), ('reye_pose', 3), ('expression', 10)):
        params[k] = np.zeros((FRAMES, n), np.float32)
    with torch.no_grad():
        result = layer(**{k: torch.as_tensor(v) for k, v in params.items()})
    world = result.vertices.numpy().astype(float)
    pelvis_error = float(np.linalg.norm(result.joints[:, 0].numpy() - pelvis, axis=1).max()*1000)
    assert pelvis_error < .001
    up = np.array([0., 0., 1.])
    root_rotations = np.stack([cv2.Rodrigues(r)[0] for r in params['global_orient']])
    horizontal = root_rotations[:, :, 0].mean(axis=0)
    right = display.unit(horizontal - up * (horizontal @ up))
    basis = np.stack((right, up, np.cross(right, up)), axis=1)
    projected = world @ basis
    low, high = projected.min(axis=(0, 1)), projected.max(axis=(0, 1))
    origin = (low + high) / 2
    origin[1] = low[1]
    view = projected - origin
    directions = (np.eye(3), display.SIDE)
    center = np.array([display.CX, display.CY])
    limits = [np.maximum((p-center)/([display.W, display.H]-center-4), -(p-center)/(center-4)).max()
              for direction in directions for p in [display.project(view @ direction, 1.)]]
    scale = min(225., 1. / max(limits))
    faces = np.asarray(layer.faces, np.int32)
    folder = out / 'frames'
    folder.mkdir()
    images = []
    for i, mesh in enumerate(view):
        panels = []
        for direction, title in zip(directions, ('Official pose / Front', 'Official pose / Side')):
            bar = np.full((34, display.W, 3), 42, np.uint8)
            cv2.putText(bar, title, (15, 23), cv2.FONT_HERSHEY_SIMPLEX, .55, (246,)*3, 1, cv2.LINE_AA)
            panels.append(np.vstack((bar, display.panel(mesh @ direction, faces, scale))))
        p = folder / f'{i:03d}.jpg'
        assert cv2.imwrite(str(p), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 94])
        images.append(p)
    encoder = module('robo_alternate_encoder', ROOT / 'runs/2026-12-02_video003_v8h_temporal/encode.py')
    encoder.OUT = out
    interpreter = read(OUTPUTS / 'initialization_ablation_20261109/model_paths.json')['body_python']
    times = np.asarray(clip['frame_times_s'])
    ticks = np.rint((times - times[0]) * 60000).astype(np.int64)
    end = round(clip['duration_s'] * 60000)
    movie = encoder.encode(Path(interpreter).parent, 'robomocap_dr03_session003_official_preview', images, ticks, end)
    assert movie['frames'] == FRAMES and movie['pts_identical'] and movie['decode_exit_status'] == 0
    return dict(movie=movie, neutral_betas=[0.]*10, neutral_model_sha256=sha(weights),
                pelvis_invariance_mm=pelvis_error, timing_ticks=ticks.tolist(), temporal_smoothing=False,
                fixed_display_scale=scale)


def main(out):
    candidates = []
    for base, short, action in CANDIDATES:
        session = OUTPUTS/base/'data/actions'/short
        result = choose_window(session, action)
        if result is None:
            continue
        clip, paths = result
        for eye in EYES:
            verify_decode(paths[eye], clip[f'{eye}_frames'])
        candidates.append((clip, paths))
        print(clip['session'], round(clip['mocap_start_s'], 3), round(clip['mocap_end_s'], 3), flush=True)
    assert candidates
    selected, paths = candidates[0]
    preview = render(out, selected, paths)
    write(out/'verification.json',dict(candidates=[c for c, _ in candidates], source_stereo_decode_frames=FRAMES,
                                        selected=selected['session'], sources_sha256={k: sha(p) for k,p in paths.items()},
                                        **preview))
    print(preview['movie'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    main(args.out.resolve())
