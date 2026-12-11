"""Render the verified squat window and inspect the earlier preview's feet."""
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
SCRIPT = RUN.parent / '2026-12-11_robomocap_alternate_clip/preview.py'
WEIGHTS = ROOT.parent / 'EgoSMPLX/common/utils/human_model_files/smplx'
spec = importlib.util.spec_from_file_location('robo_alternate_preview', SCRIPT)
preview = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preview)


def read_clip(clips, index):
    base, short, action = preview.CANDIDATES[index]
    session = OUTS / base / 'data/actions' / short
    clip, paths = preview.choose_window(session, action)
    assert clip == clips['candidates'][index]
    return clip, paths


def render_squat(out, clips):
    clip, paths = read_clip(clips, 1)
    for eye in preview.EYES:
        preview.verify_decode(paths[eye], clip[f'{eye}_frames'])
    result = preview.render(out, clip, paths)
    old_path = ROOT / result['movie']['path']
    movie = out / 'robomocap_d03_session013_squat_official.mp4'
    assert not movie.exists()
    old_path.rename(movie)
    old_path.with_suffix('.ffconcat').rename(movie.with_suffix('.ffconcat'))
    assert sha(movie) == result['movie']['sha256']
    result['movie']['path'] = str(movie.relative_to(ROOT))
    midpoint = clip['frames'] // 2
    result['still_midpoint'] = str((out/'frames'/f'{midpoint:03d}.jpg').relative_to(ROOT))
    return dict(clip=clip, sources_sha256={k: sha(p) for k, p in paths.items()}, **result)


def reconstruct(parameters, pelvis, gender, betas):
    filename = WEIGHTS / f'SMPLX_{gender.upper()}.npz'
    layer = smplx.SMPLX(str(filename), gender=gender, num_betas=len(betas),
                        use_pca=False, flat_hand_mean=True).eval()
    params = dict(parameters)
    count = len(pelvis)
    params['betas'] = np.broadcast_to(betas, (count, len(betas))).copy()
    rest_vertices = layer.v_template + torch.einsum('k,vck->vc', torch.from_numpy(betas), layer.shapedirs)
    rest = (layer.J_regressor @ rest_vertices).numpy()
    params['transl'] = pelvis - rest[0]
    for k, n in (('jaw_pose', 3), ('leye_pose', 3), ('reye_pose', 3), ('expression', 10)):
        params[k] = np.zeros((count, n), np.float32)
    with torch.no_grad():
        state = layer(**{k: torch.as_tensor(value, dtype=torch.float32) for k, value in params.items()})
    assert np.linalg.norm(state.joints[:, 0].numpy() - pelvis, axis=1).max() < 1e-6
    return state.vertices.numpy().astype(float), np.asarray(layer.faces, np.int32), rest, sha(filename)


def panel(v, faces, scale, label):
    bar = np.full((34, display.W, 3), 42, np.uint8)
    cv2.putText(bar, label, (15, 23), cv2.FONT_HERSHEY_SIMPLEX, .55, (246,)*3, 1, cv2.LINE_AA)
    return np.vstack((bar, display.panel(v, faces, scale)))


def foot_audit(out, clips):
    clip, paths = read_clip(clips, 0)
    assert sha(paths['motion']) == clips['sources_sha256']['motion']
    assert sha(ROOT / clips['movie']['path']) == clips['movie']['sha256']
    ids = clip['official_motion_indices']
    count = len(ids)
    with np.load(paths['motion'], allow_pickle=False) as motion:
        gender = motion['gender'].item()
        if isinstance(gender, bytes):
            gender = gender.decode('ascii')
        betas = motion['betas'].astype(np.float32).reshape(-1)
        keys = ('global_orient', 'body_pose', 'left_hand_pose', 'right_hand_pose')
        parameters = {k: motion[k][ids].reshape(count, -1).astype(np.float32) for k in keys}
        pelvis = motion['pelvis'][ids].astype(np.float32)
    models = {
        'neutral': reconstruct(parameters, pelvis, 'neutral', np.zeros(10, np.float32)),
        'official_shape': reconstruct(parameters, pelvis, gender.lower(), betas),
    }
    neutral, faces, rest, neutral_hash = models['neutral']
    assert neutral_hash == clips['neutral_model_sha256']
    assert np.array_equal(models['official_shape'][1], faces)
    patches = display.SOLE_PATCHES
    ankles = np.linalg.norm(neutral[:, patches].mean(axis=(2, 3))[:, :, None] -
                            reconstruct_ankles(neutral, rest, parameters, pelvis)[:, None], axis=-1)
    side_indices = np.argmin(ankles.mean(axis=0), axis=1)
    assert sorted(side_indices.tolist()) == [0, 1]
    floor_z = float(neutral[..., 2].min())
    pose = parameters['body_pose'].reshape(count, 21, 3)
    i = 45
    measurements = {}
    for name, (mesh, _, _, digest) in models.items():
        marks = mesh[:, patches, 2].mean(axis=3)
        heel = marks[..., 0][:, np.argsort(side_indices)]
        toes = marks[..., 1:].mean(axis=-1)[:, np.argsort(side_indices)]
        low = mesh[:, patches, 2].min(axis=(1, 2, 3))
        samples = {
            'heel_z_from_preview_floor_mm': (heel - floor_z) * 1000,
            'forefoot_z_from_preview_floor_mm': (toes - floor_z) * 1000,
            'forefoot_minus_heel_mm': (toes - heel) * 1000,
        }
        measurements[name] = dict(
            model_sha256=digest, mesh_min_z_from_preview_floor_mm=float((mesh[..., 2].min()-floor_z)*1000),
            example={k: a[i].tolist() for k, a in samples.items()},
            ranges={k: [a.min(axis=0).tolist(), a.max(axis=0).tolist()] for k, a in samples.items()},
            lowest_sole_from_own_min_mm=((low-low.min())*1000).tolist(),
            series={k: a.tolist() for k, a in samples.items()},
        )

    up = np.array([0., 0., 1.])
    rotations = np.stack([cv2.Rodrigues(v)[0] for v in parameters['global_orient']])
    horizontal = rotations[:, :, 0].mean(axis=0)
    right = display.unit(horizontal - up * (horizontal @ up))
    basis = np.stack((right, up, np.cross(right, up)), axis=1)
    neutral_view = neutral @ basis
    v_min, v_max = neutral_view.min(axis=(0, 1)), neutral_view.max(axis=(0, 1))
    origin = (v_min + v_max)/2
    origin[1] = floor_z
    scale = clips['fixed_display_scale']
    labels = ('Neutral zero beta', 'Official subject shape')
    tiles = []
    for (mesh, _, _, _), label in zip(models.values(), labels):
        v = (mesh[i] @ basis - origin) @ display.SIDE
        tiles.append(panel(v, faces, scale, label))
    picture = out / 'dr03_session003_foot_comparison.jpg'
    assert cv2.imwrite(str(picture), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return dict(
        session=clip['session'], frame=clip['left_frames'][i],
        time_in_preview_s=clip['frame_times_s'][i]-clip['frame_times_s'][0],
        source_motion_sha256=sha(paths['motion']), preview_sha256=clips['movie']['sha256'],
        side_order=['left','right'], per_clip_min_world_z_m=floor_z, pitch_deg=float(np.rad2deg(display.PITCH)),
        official_local_ankle_rotation_deg=np.rad2deg(pose[i, [6, 7]]).tolist(),
        official_local_foot_rotation_deg=np.rad2deg(pose[i, [9, 10]]).tolist(),
        individual_shape=dict(template=gender.lower(), beta_count=len(betas)),
        shared_pose_and_pelvis=True, per_frame_floor_alignment=False, measurements=measurements,
        picture=dict(path=str(picture.relative_to(ROOT)), sha256=sha(picture)),
    )


def reconstruct_ankles(mesh, rest, parameters, pelvis):
    """Identify the sole patches using hips on the left and right of the root."""
    root = np.stack([cv2.Rodrigues(v)[0] for v in parameters['global_orient']])
    offsets = rest[[7, 8]] - rest[0]
    return pelvis[:, None] + np.einsum('fij,kj->fki',root,offsets)


def main(out):
    clips = read(PRIOR / 'verification.json')
    squat = render_squat(out, clips)
    feet = foot_audit(out, clips)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    write(out / 'verification.json',
          dict(squat=squat, feet=feet, execution_head=commit, worktree_dirty=True, exit_status=0))
    print(squat['movie'], flush=True)
    print(feet['frame'], {k: v['example'] for k,v in feet['measurements'].items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    main(args.out.resolve())
