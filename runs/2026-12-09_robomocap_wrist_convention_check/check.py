"""Compare the two official releases on the same RoboMoCap video frames."""
import argparse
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
OUT = ROOT / 'outputs/robomocap_wrist_convention_check_20261209'
REVISION = '9f8bd3fef17c236fd6521e47dd7ba909d76bbe9d'
MOTION_HASH = '356d85a2718eca549757b4fca448f40ed888e843be088c880523ae74630a9f46'
MANO_HASH = '4b2d26830817984a0a7d8d96f6f3566cdd5c4f9f0bd94afcad97ca0eef0962e3'
METADATA_HASH = '98e7046d616bfce34dfbedd995c270736ba9f985cfe6bd821a2e3f185471a1a3'
OLD_HASH = 'ceb93565eebec96fe39f00d83a7206e21848ec8a58c2d4d48e5b73d75b5b6607'
JOINTS = (20, 21)
CHAINS = ((18, 20), (19, 21))
POSE_KEYS = ('global_orient', 'body_pose', 'left_hand_pose', 'right_hand_pose')
sys.path.insert(0, str(RUN.parent / '2026-12-09_robomocap_official_elbow_diagnosis'))
import audit_elbow as audit

source = audit.reference
torso = source.torso
floor = source.floor


def model(gender, count):
    weight = ROOT.parent / 'EgoSMPLX/common/utils/human_model_files/smplx' / f'SMPLX_{gender.upper()}.npz'
    actor = smplx.SMPLX(str(weight), gender=gender, num_betas=count,
                        use_pca=False, flat_hand_mean=True).eval()
    return actor, sha(weight)


def reconstruct(actor, clip, betas, native):
    count = len(clip['t'])
    betas = np.asarray(betas, dtype=np.float32)
    template = actor.v_template.numpy() + np.einsum('k,vck->vc', betas, actor.shapedirs.numpy())
    rest = actor.J_regressor.numpy() @ template
    params = {key: clip[key].reshape(count, -1) for key in POSE_KEYS}
    params['betas'] = np.repeat(betas[None], count, axis=0)
    params['transl'] = clip['transl'] if native else clip['pelvis'] - rest[0]
    for key, size in (('jaw_pose', 3), ('leye_pose', 3), ('reye_pose', 3), ('expression', 10)):
        params[key] = np.zeros((count, size), dtype=np.float32)
    mesh, joints, _ = audit.forward(actor, params)
    return mesh, joints, template, rest


def track(path, indices):
    with np.load(path, allow_pickle=False) as data:
        keys = (*POSE_KEYS, 't', 'frame_index', 'valid', 'pelvis', 'transl', 'T_world_wrist')
        clip = {key: data[key][indices] for key in keys}
        clip.update({key: data[key] for key in ('gender', 'betas', 'wrist_names', 'hands_observed')})
        if 'hand_observed' in data:
            clip['hand_observed'] = data['hand_observed'][indices]
            clip['hand_state'] = data['hand_state'][indices]
            clip['hand_state_names'] = data['hand_state_names']
    assert clip['valid'].all()
    return clip


def world_wrist(clip, parents):
    body = np.concatenate((clip['global_orient'][:, None], clip['body_pose']), axis=1)
    local = Rotation.from_rotvec(body.reshape(-1, 3)).as_matrix().reshape((-1, 22, 3, 3))
    world = local.copy()
    for i, parent in enumerate(parents[1:22], start=1):
        world[:, i] = world[:, parent] @ local[:, i]
    return world[:, JOINTS]


def angles(a, b):
    delta = np.swapaxes(a, -1, -2) @ b
    return np.rad2deg(Rotation.from_matrix(delta.reshape(-1, 3, 3)).magnitude()).reshape(delta.shape[:-2])


def wrist_audit(clip, joints, world):
    anchor = clip['T_world_wrist']
    positions = joints[:, JOINTS].astype(float)
    same = np.linalg.norm(positions - anchor[..., :3, 3], axis=-1) * 1000
    swap = np.linalg.norm(positions - anchor[:, ::-1, :3, 3], axis=-1) * 1000
    same_axes = angles(world, anchor[..., :3, :3])
    swap_axes = angles(world, anchor[:, ::-1, :3, :3])
    return (same, swap, same_axes, swap_axes)


def elbow_width(meshes, template, rest, faces):
    cuts = [[audit.LOOPS.section(template, faces, rest[e], torso.unit(rest[w] - rest[e]), 0.)]
            for e, w in CHAINS]
    return [np.array(audit.measures(audit.contours(mesh, cuts)))[:, 0, 0].tolist() for mesh in meshes]


def near_tracker(clip):
    with np.load(OUT / 'input/hands_mano.npz', allow_pickle=False) as data:
        times = data['t']
        right = np.searchsorted(times, clip['t']).clip(1, len(times) - 1)
        left = right - 1
        indices = np.where(clip['t'] - times[left] <= times[right] - clip['t'], left, right)
        f = data['wrist'][indices]
        keep = data['detected'][indices] & data['usable'][indices] & np.isfinite(f).all(axis=-1)
        names = data['slot_names'].tolist()
    assert [s.lower() for s in names] == ['left', 'right']
    p = clip['T_world_wrist'][..., :3, 3]
    same = np.linalg.norm(f - p, axis=-1) * 1000
    opposite = np.linalg.norm(f - p[:, ::-1], axis=-1) * 1000
    time_ms = np.abs(times[indices] - clip['t']) * 1000
    return names, keep, same, opposite, time_ms


def encode(meshes, faces, frames, archive):
    basis = np.array(archive['floor']['basis'])
    origin = np.array(archive['floor']['origin_in_view_m'])
    floor.SCALE = archive['floor']['scale_px_per_m']
    patches = np.array(read(floor.PATCHES)['neutral_sole_vertex_patches'])
    labels = dict(neutral='Current official pose / zero beta', native='Current release / fitted shape')
    views = {name: mesh @ basis - origin for name, mesh in meshes.items()}
    # The fitted actor is shorter than the neutral template. Set one display
    # floor for its whole clip, without moving individual frames or joints.
    native_floor_offset = float(views['native'][..., 1].min())
    views['native'][..., 1] -= native_floor_offset
    paths = {name: [] for name in (*labels, 'comparison')}
    for name in paths:
        (OUT / name).mkdir(exist_ok=True)
    old = ROOT / 'outputs/robomocap_official_elbow_video_20261209/repaired'
    for i, frame in enumerate(frames):
        key = f'robo{frame:04d}'
        images = {k: torso.render_panel(views[k][i], faces, patches, title)
                  for k, title in labels.items()}
        previous = cv2.imread(str(old / f'{key}.jpg'))
        assert previous is not None and previous.shape == images['neutral'].shape
        previous[:34] = 42
        for x, view in ((0, 'Front'), (430, 'Side')):
            cv2.putText(previous, f'Previous elbow repair | {view}', (x + 13, 23),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (246,) * 3, 1, cv2.LINE_AA)
        images['comparison'] = np.hstack((previous, images['neutral']))
        for name, image in images.items():
            location = OUT / name / f'{key}.jpg'
            assert cv2.imwrite(str(location), image, [cv2.IMWRITE_JPEG_QUALITY, 94])
            paths[name].append(location)
    encoder = torso.module('wrist_convention_encoder', ROOT / 'runs/2026-12-02_video003_v8h_temporal/encode.py')
    encoder.OUT = OUT
    ff = Path(read(ROOT / 'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    ticks = np.array(archive['timing_ticks'])
    end = archive['videos']['official_pose_zero_beta']['stream']['duration_ts']
    videos = {name: encoder.encode(ff, f'robomocap_current_official_{name}', items, ticks, end)
              for name, items in paths.items()}
    for name, clip in videos.items():
        assert (clip['stream']['width'], clip['stream']['height']) == (1720 if name == 'comparison' else 860, 582)
    return videos, native_floor_offset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--measure-only', action='store_true')
    options = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    rows = read(source.WORK / 'comparison.json')['rows']
    indices = [r['reference_index'] for r in rows]
    frames = [r['frame'] for r in rows]
    session = source.WORK / read(source.WORK / 'window.json')['session']
    old_path = session / 'motions/smplx.npz'
    new_path = OUT / 'input/smplx.npz'
    meta_path = OUT / 'input/meta.json'
    assert sha(old_path) == OLD_HASH and sha(new_path) == MOTION_HASH
    assert sha(meta_path) == METADATA_HASH and sha(OUT / 'input/hands_mano.npz') == MANO_HASH
    clips = {name: track(path, indices) for name, path in (('old', old_path), ('current', new_path))}
    old, new = clips['old'], clips['current']
    assert np.array_equal(old['t'], new['t'])
    assert np.array_equal(old['frame_index'], new['frame_index'])
    assert old['wrist_names'].tolist() == new['wrist_names'].tolist() == ['left_wrist', 'right_wrist']
    assert new['gender'].item() == old['gender'].item()
    actor, actor_hash = model(new['gender'].item(), len(new['betas']))
    neutral, neutral_hash = model('neutral', 10)
    assert np.array_equal(neutral.faces, actor.faces)
    assert actor.parents[list(JOINTS)].tolist() == [18, 19]
    archive = read(audit.SOURCE / 'verification.json')
    assert archive['frames'] == frames
    meta = read(meta_path)
    old_meta = read(session / 'meta.json')
    evidence = dict(current_revision=REVISION, motion_sha256=MOTION_HASH, old_motion_sha256=OLD_HASH,
                    hands_mano_sha256=MANO_HASH, metadata_sha256=METADATA_HASH,
                    actor_weight_sha256=actor_hash, neutral_weight_sha256=neutral_hash,
                    session='DR03/session_007', frames=frames, start_s=rows[0]['timestamp_s'],
                    end_s=rows[-1]['timestamp_s'], reference_indices=indices,
                    wrist_names=new['wrist_names'].tolist(), gender=new['gender'].item(),
                    beta_count=len(new['betas']), betas_identical=bool(np.array_equal(old['betas'], new['betas'])),
                    view_basis_det=float(np.linalg.det(archive['floor']['basis'])),
                    site_interactive_example='HH03', site_example_title='Handover while walking')
    angles_by_release = {}
    mesh_by_version = {}
    per_frame = [dict(frame=f, t=float(t)) for f, t in zip(frames, new['t'])]
    for name, clip in clips.items():
        release_meta = old_meta if name == 'old' else meta
        mesh, joints, template, rest = reconstruct(actor, clip, clip['betas'], native=True)
        rotation = world_wrist(clip, actor.parents.numpy())
        angles_by_release[name] = rotation
        metrics = wrist_audit(clip, joints, rotation)
        palm_state = np.stack([np.any(clip[k] != 0, axis=(1, 2)) for k in POSE_KEYS[2:]], axis=1)
        sections = elbow_width(mesh, template, rest, actor.faces)
        for record, values, active, width in zip(per_frame, zip(*metrics), palm_state, sections):
            record[name] = dict(zip(('same_side_mm', 'opposite_side_mm', 'same_axes_deg', 'opposite_axes_deg'),
                                    (v.tolist() for v in values)))
            record[name].update(fingers_nonzero=active.tolist(), elbow_diameter_mm=width)
        correction = release_meta['smplx']['wrist_correction']
        evidence[name] = dict(finger_nonzero_frames=palm_state.sum(axis=0).tolist(),
                              matched_same_side_frames=(metrics[0] < metrics[1]).sum(axis=0).tolist(),
                              same_side_mm_max=metrics[0].max(axis=0).tolist(),
                              opposite_side_mm_median=np.median(metrics[1], axis=0).tolist(),
                              same_axes_deg_max=metrics[2].max(axis=0).tolist(),
                              elbow_diameter_mm_median=np.median(sections, axis=0).tolist(),
                              Q_deg=[correction[side]['Q_deg'] for side in ('left', 'right')],
                              pelvis_error_mm=float(np.max(np.linalg.norm(joints[:, 0] - clip['pelvis'], axis=1)) * 1000))
        if name == 'current':
            mesh_by_version['native'] = mesh
            state_names = clip['hand_state_names'].tolist()
            for record, mask, codes in zip(per_frame, clip['hand_observed'], clip['hand_state']):
                record[name].update(hand_observed=mask.tolist(), hand_state=[state_names[i] for i in codes])
            evidence[name]['hand_observed_frames'] = clip['hand_observed'].sum(axis=0).tolist()
            evidence[name]['hand_states'] = {s: (clip['hand_state'] == i).sum(axis=0).tolist()
                                              for i, s in enumerate(state_names)}
    mesh, joints, template, rest = reconstruct(neutral, new, np.zeros(10), native=False)
    mesh_by_version['neutral'] = mesh
    evidence['current_neutral_elbow_diameter_mm_median'] = np.median(
        elbow_width(mesh, template, rest, neutral.faces), axis=0).tolist()
    names, keep, same, opposite, delta_ms = near_tracker(new)
    changes = angles(angles_by_release['old'], angles_by_release['current'])
    for record, valid, distances, cross, dt, change in zip(per_frame, keep, same, opposite, delta_ms, changes):
        record['tracker'] = dict(detected_usable=valid.tolist(), delta_ms=float(dt),
                                 same_side_mm=[float(s) if ok else None for s, ok in zip(distances, valid)],
                                 opposite_side_mm=[float(s) if ok else None for s, ok in zip(cross, valid)])
        record['old_to_current_wrist_angle_deg'] = change.tolist()
    evidence['tracker'] = dict(names=names, detected_usable_frames=keep.sum(axis=0).tolist(),
                               closer_to_same_side_frames=((same < opposite) & keep).sum(axis=0).tolist(),
                               max_sync_ms=float(delta_ms.max()))
    evidence['old_to_current_wrist_angle_deg_median'] = np.median(changes, axis=0).tolist()
    evidence['max_body_video_delta_ms'] = float(np.max(np.abs(new['t'] - [r['timestamp_s'] for r in rows])) * 1000)
    write(OUT / 'wrist_frames.json', per_frame)
    write(OUT / 'verification.json', evidence)
    print('Wrist and hand audit complete.', flush=True)
    if not options.measure_only:
        evidence['videos'], evidence['native_display_floor_offset_m'] = encode(
            mesh_by_version, actor.faces.astype(np.int32), frames, archive)
        evidence['exit_status'] = 0
        write(OUT / 'verification.json', evidence)
        print('All clips decoded and matched the source frame timestamps.', flush=True)


if __name__ == '__main__':
    main()
