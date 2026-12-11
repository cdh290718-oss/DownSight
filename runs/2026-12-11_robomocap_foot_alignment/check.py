"""Separate fitted RoboMoCap foot geometry from preview projection and raw marker motion."""
import argparse
import importlib.util
from pathlib import Path
import subprocess

import cv2
import numpy as np
import smplx
import torch

from egosmplx_pipeline import golden_d_views as display
from egosmplx_pipeline.io import read, sha, write

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUTS = ROOT / 'outputs'
PRIOR = OUTS / 'robomocap_alternate_clip_20261211'
WEIGHTS = ROOT.parent / 'EgoSMPLX/common/utils/human_model_files/smplx'
SCRIPT = RUN.parent / '2026-12-11_robomocap_alternate_clip/preview.py'
spec = importlib.util.spec_from_file_location('robo_alignment_preview', SCRIPT)
preview = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preview)
MARKERS = ['Heel', 'MT1', 'MT5', 'Toe']
SIDES = ('L', 'R')


def load_motion(path, clip):
    ids = clip['official_motion_indices']
    with np.load(path, allow_pickle=False) as motion:
        assert motion['valid'][ids].all()
        keys = ('global_orient', 'body_pose', 'left_hand_pose', 'right_hand_pose', 'transl')
        param = {k: motion[k][ids].reshape(len(ids), -1).astype(np.float32) for k in keys}
        gender = motion['gender'].item()
        gender = gender.decode() if isinstance(gender, bytes) else gender
        return param, motion['pelvis'][ids], motion['betas'].astype(np.float32).reshape(-1), gender.lower(), motion['t'][ids]


def mesh(param, pelvis, betas, gender, use_source_translation):
    path = WEIGHTS / f'SMPLX_{gender.upper()}.npz'
    neutral = smplx.SMPLX(str(path), gender=gender, num_betas=len(betas),
                          flat_hand_mean=True, use_pca=False).eval()
    n = len(pelvis)
    rest = neutral.v_template + torch.einsum('k,vck->vc', torch.from_numpy(betas), neutral.shapedirs)
    joints = (neutral.J_regressor @ rest).detach().numpy()
    with torch.no_grad():
        values = dict(param, betas=np.broadcast_to(betas, (n, len(betas))).copy())
        if not use_source_translation:
            values['transl'] = pelvis - joints[0]
        for k, d in (('jaw_pose', 3), ('leye_pose', 3), ('reye_pose', 3), ('expression', 10)):
            values[k] = np.zeros((n, d), np.float32)
        result = neutral(**{k: torch.as_tensor(v, dtype=torch.float32) for k, v in values.items()})
    error = float(np.linalg.norm(result.joints[:,0].numpy() - pelvis, axis=1).max() * 1000.)
    assert error < 2
    rest = rest.detach().numpy()
    patches = display.SOLE_PATCHES
    centers = rest[patches].mean(axis=1)
    match = np.argmin(np.linalg.norm(centers[:,0,None] - joints[None,[7,8]],axis=-1),axis=1)
    assert sorted(match.tolist()) == [0,1]
    resolved = []
    for side, patch_index in enumerate(np.argsort(match)):
        soles = patches[patch_index]
        x = centers[patch_index, 1:, 0]
        medial = int(np.argmin(x) if joints[7+side,0] > joints[0,0] else np.argmax(x))
        resolved.append(soles[[0, 1+medial, 2-medial]])
    vertices = result.vertices.numpy().astype(float)
    landmarks = vertices[:, np.asarray(resolved)].mean(axis=3)
    groups = neutral.lbs_weights.detach().numpy().argmax(axis=1)
    foot_ids = [np.flatnonzero(np.isin(groups, (7, 10))), np.flatnonzero(np.isin(groups, (8, 11)))]
    return vertices, landmarks, foot_ids, sha(path), error


def direction(landmarks):
    ahead = landmarks[..., 1:3, :].mean(axis=-2) - landmarks[..., 0, :]
    across = landmarks[..., 2, :] - landmarks[..., 1, :]
    return ahead, across


def inclination(vector):
    return np.rad2deg(np.arctan2(vector[..., 2], np.linalg.norm(vector[..., :2], axis=-1)))


def marker_motion(path, motion_times):
    with np.load(path, allow_pickle=False) as raw:
        assert 'Z-up' in raw['frame'].item()
        names = raw['marker_names'].tolist()
        lookup = np.array([[names.index(side + name) for name in MARKERS] for side in SIDES])
        ids = preview.nearest_indices(raw['t'], motion_times)
        np.testing.assert_allclose(raw['t'][ids], motion_times, rtol=0, atol=1e-6)
        values = raw['markers_m'][ids][:, lookup].astype(float)
        good = raw['visible'][ids][:, lookup] & ~raw['relabelled'][ids][:, lookup]
        valid = good[...,:3].all(axis=2) & np.isfinite(values[...,:3,:]).all(axis=(2,3))
    return values, good, valid


def frame_tiles(canvas, centers, good, mesh_foot):
    result = canvas.copy()
    for side, (cloud, points, seen) in enumerate(zip(mesh_foot, centers, good)):
        color = ((37, 224, 255), (140, 210, 105))[side]
        finite = np.isfinite(cloud).all(axis=1)
        hull = cv2.convexHull(np.rint(cloud[finite]).astype(np.int32)) if finite.sum() >= 3 else None
        if hull is not None:
            cv2.polylines(result, [hull], True, color, 2, cv2.LINE_AA)
        for point, valid in zip(points, seen):
            if valid and np.isfinite(point).all():
                cv2.circle(result, tuple(np.rint(point).astype(int)), 4, (225, 53, 255), -1, cv2.LINE_AA)
    return result


def project(xyz, transform, camera):
    viewed = xyz @ transform[:3,:3].T + transform[:3,3]
    flat = viewed.reshape(-1, 3)
    output = np.full((len(flat), 2), np.nan)
    front = np.isfinite(flat).all(axis=1) & (flat[:, 2] > 0)
    if front.any():
        uv, _ = cv2.fisheye.projectPoints(flat[front].reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                                         np.asarray(camera['K']), np.asarray(camera['D']))
        output[front] = uv.reshape(-1, 2)
    return output.reshape(*xyz.shape[:-1],2)


def camera_files(data, poses, eye, frame):
    key = eye + '_eye'
    k = data[key]['intrinsics']
    assert data[key]['distortion_model'] == 'equidistant'
    camera = dict(K=[[k['fx'],0,k['cx']],[0,k['fy'],k['cy']],[0,0,1]],
                  D=data[key]['distortion_coeffs'], width=k['width'], height=k['height'])
    assert poses['valid_'+key][frame]
    return camera, np.linalg.inv(poses['T_world_'+key][frame].astype(float))


def label(image, title):
    out = cv2.copyMakeBorder(image, 25, 0, 0, 0, cv2.BORDER_CONSTANT, value=(33,33,33))
    cv2.putText(out, title, (8,18), cv2.FONT_HERSHEY_SIMPLEX, .47,(247,247,247),1,cv2.LINE_AA)
    return out


def fit_image(image, width, height):
    scale = min(width / image.shape[1], height / image.shape[0])
    fitted = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    y, x = (height - fitted.shape[0]) // 2, (width - fitted.shape[1]) // 2
    canvas = np.full((height, width, 3), 33, dtype=np.uint8)
    canvas[y:y+fitted.shape[0], x:x+fitted.shape[1]] = fitted
    return canvas


def make_sheet(out, tag, clip, paths, frames, vertices, foot_ids, raw, marker_valid, preview_dir):
    cams = read(paths['calibration'])['cameras']
    strips = []
    with np.load(paths['cameras'], allow_pickle=False) as poses:
        for i in frames:
            cells = []
            for eye in ('left', 'right'):
                frame = clip[f'{eye}_frames'][i]
                camera, transform = camera_files(cams, poses, eye, frame)
                mesh2d = [project(vertices[i, inds], transform, camera) for inds in foot_ids]
                marker2d = project(raw[i], transform, camera)
                assert any(np.isfinite(uv).any() for uv in mesh2d)
                cap = cv2.VideoCapture(str(paths[eye]))
                try:
                    assert cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
                    ok, photo = cap.read()
                    assert ok and int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == frame+1
                finally:
                    cap.release()
                overlay = frame_tiles(photo, marker2d, marker_valid[i], mesh2d)
                uv = np.concatenate(mesh2d, axis=0)
                finite = np.isfinite(uv).all(axis=1)
                if finite.any():
                    low = np.floor(uv[finite].min(axis=0)-50).astype(int)
                    high = np.ceil(uv[finite].max(axis=0)+50).astype(int)
                    lo = np.maximum(low, 0)
                    hi = np.minimum(high, [camera['width'],camera['height']])
                    if (hi-lo > 0).all():
                        photo = photo[lo[1]:hi[1],lo[0]:hi[0]]
                        overlay = overlay[lo[1]:hi[1],lo[0]:hi[0]]
                for image, suffix in ((photo, 'raw'), (overlay, 'mesh + markers')):
                    cells.append(label(fit_image(image, 290, 230), f'{eye} {frame}  {suffix}'))
            jpg = preview_dir / 'frames' / f'{i:03d}.jpg'
            show = cv2.imread(str(jpg))
            assert show is not None
            lower = show[show.shape[0]//2:]
            cells.insert(0,label(fit_image(lower, 430, 230), 'standard preview'))
            strips.append(np.hstack(cells))
    path = out / f'{tag}_foot_fisheye_comparison.jpg'
    assert cv2.imwrite(str(path), np.vstack(strips), [cv2.IMWRITE_JPEG_QUALITY, 93])
    return dict(path=str(path.relative_to(ROOT)), sha256=sha(path), sampled_left_frames=[clip['left_frames'][i] for i in frames])


def summary(a, keep):
    result = []
    for s in range(2):
        selected = a[keep[:,s],s]
        assert len(selected)
        result.append(dict(n=len(selected), median=float(np.median(selected)),
                           p95_absolute=float(np.percentile(np.abs(selected), 95)),
                           frames_over_10_deg=int((np.abs(selected)>10).sum())))
    return result


def check(out, previous, index, tag, preview_dir):
    base, short, action = preview.CANDIDATES[index]
    clip, paths = preview.choose_window(OUTS/base/'data/actions'/short, action)
    assert clip == previous['candidates'][index]
    param, pelvis, betas, gender, times = load_motion(paths['motion'], clip)
    markers_file = out / f'{tag}_markers.npz'
    markers, good, valid = marker_motion(markers_file, times)
    raw, official, foot_ids, official_id, official_pelvis_error = mesh(param, pelvis, betas, gender, True)
    _, standard, _, standard_id, _ = mesh(param, pelvis, np.zeros(10, np.float32), 'neutral', False)
    categories = dict(official=official, neutral=standard, measured=markers)
    angles = {}
    for name, landmarks in categories.items():
        fore, transverse = direction(landmarks)
        angles[name] = dict(pitch=inclination(fore), roll=inclination(transverse))
    foot_speed = np.max(np.linalg.norm(np.gradient(markers[...,:3,:], axis=0)/np.gradient(times)[:,None,None,None],
                                       axis=-1),axis=-1)
    planted = valid & (foot_speed < .18)
    groups = {'all_with_markers':valid, 'low_speed_markers':planted}
    metrics = {}
    for group, keep in groups.items():
        metrics[group] = {}
        for kind in ('roll','pitch'):
            model = angles['official'][kind]
            neutral = angles['neutral'][kind]
            marker = angles['measured'][kind]
            metrics[group][kind] = dict(official=summary(model,keep), neutral=summary(neutral,keep),
                                        measured=summary(marker,keep), official_minus_marker=summary(model-marker,keep),
                                        neutral_minus_official=summary(neutral-model,keep))
    possible = np.flatnonzero(planted.all(axis=1))
    gap = np.max(np.abs(angles['official']['roll']-angles['measured']['roll']), axis=1)
    representative = {45, 15, 75}
    if len(possible):
        representative.add(int(possible[np.argmax(gap[possible])]))
    sheet = make_sheet(out, tag, clip, paths, sorted(representative), raw, foot_ids, markers, good, preview_dir)
    rows = []
    for i, frame in enumerate(clip['left_frames']):
        item = dict(frame=frame, marker_visible=valid[i].tolist(), marker_low_speed=planted[i].tolist())
        for name, values in angles.items():
            item[name] = {angle: [float(a) if np.isfinite(a) and (name!='measured' or valid[i,s]) else None
                                  for s,a in enumerate(arr[i])] for angle,arr in values.items()}
        rows.append(item)
    ankle_rotations = param['body_pose'].reshape(len(rows),21,3)[:, [6,7]]
    ankle_norms = np.rad2deg(np.linalg.norm(ankle_rotations, axis=-1))
    return dict(session=clip['session'], frames=len(rows), motion_sha256=sha(paths['motion']),
                marker_sha256=sha(markers_file), official_model_sha256=official_id,
                standard_model_sha256=standard_id, direct_raw_translation=True,
                official_pelvis_max_reload_mm=official_pelvis_error,
                official_local_ankle_rotation_angle_deg_median=np.median(ankle_norms, axis=0).tolist(),
                image_inputs_sha256={k: sha(paths[k]) for k in ('left','right','calibration','cameras')},
                metrics=metrics, rows=rows, sheet=sheet)


def main(out):
    previous = read(OUTS/'robomocap_alternate_clip_20261211/verification.json')
    jobs = ((0,'DR03_session003',OUTS/'robomocap_alternate_clip_20261211'),
            (1,'D03_session013',OUTS/'robomocap_squat_and_feet_20261211'))
    data = {tag: check(out, previous, i, tag, images) for i,tag,images in jobs}
    commit = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT,text=True).strip()
    write(out/'verification.json', dict(roll='MT5 higher is positive',pitch='forefoot higher is positive',
                                        low_speed_foot_points_m_s=.18, side_order=SIDES,
                                        execution_head=commit, execution_worktree_dirty=True, exit_status=0,
                                        sessions=data))
    for name, row in data.items():
        print(name, row['metrics']['all_with_markers']['roll'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    main(args.out.resolve())
