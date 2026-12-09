"""Render a controlled swap of three local SMPL-X spine rotations."""
import argparse
import hashlib
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from egosmplx_pipeline import golden_d_views as display
from egosmplx_pipeline.io import read, sha, write

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'runs/2026-12-09_robomocap_silhouette_diagnosis'))
from audit_robo import WORK, prominence, src, torso, torso_pitch

SPINE_NAMES = ('spine1', 'spine2', 'spine3')
LOWER_BODY = [0, 1, 2, 4, 5, 7, 8, 10, 11]
FRAME = 216


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def original_pose(path, frame):
    with np.load(path, allow_pickle=False) as track:
        i, = np.flatnonzero(track['frames'] == frame)
        return track['pose'][i], {k: track[k][i] for k in ('betas', 'global0')}


def fitted_pose(path):
    with np.load(path, allow_pickle=False) as fit:
        return fit['pose'], {k: fit[k] for k in ('betas', 'global0')}


def profile(vertices, faces, title, scale):
    picture = display.panel(vertices @ display.SIDE, faces, scale)
    bar = np.full((34, display.W, 3), 42, np.uint8)
    cv2.putText(bar, title, (15, 23), cv2.FONT_HERSHEY_SIMPLEX, .54,
                (246,) * 3, 1, cv2.LINE_AA)
    return np.vstack((bar, picture))


def run(out):
    # v10h stores its root orientation as a local increment and a separate seed.
    from smplx.joint_names import JOINT_NAMES

    joint_ids = [JOINT_NAMES.index(name) for name in SPINE_NAMES]
    assert tuple(joint_ids) == torso.SPINE
    pose_ids = np.asarray(joint_ids) - 1
    baseline_archive = WORK / 'smoothing_20261209/verified_poses.npz'
    direct = ROOT / 'outputs/robomocap_v10h_official2d_20261209'
    direct_archive = direct / 'pose.npz'
    direct_receipt = read(direct / 'render_evidence.json')
    assert sha(baseline_archive) == direct_receipt['pose_archive_sha256']
    originals = {
        'sapiens2_v10h': original_pose(baseline_archive, FRAME),
        'official_2d_v10h': fitted_pose(direct_archive),
    }
    receipts = {
        'sapiens2_v10h': direct_receipt['v10h_sapiens2'],
        'official_2d_v10h': direct_receipt['v10h_official_2d'],
    }
    saved = ROOT / 'outputs/robomocap_official_pose_standard_shape_20261209/verification.json'
    view = read(saved)
    basis = np.asarray(view['floor']['basis'])
    origin = np.asarray(view['floor']['origin_in_view_m'])
    assert np.allclose(basis.T @ basis, np.eye(3)) and np.isclose(np.linalg.det(basis), 1)
    assert np.array_equal(basis[:, 1], [0, 0, 1])
    assert not np.any(view['beta'])
    original_window = read(WORK / 'window.json')
    session = WORK / original_window['session']
    row = next(row for row in original_window['pairs'] if row['left_frame'] == FRAME)
    index = view['source_reference_indices'][view['frames'].index(FRAME)]
    assert index == direct_receipt['projection']['reference_index']
    motion, cameras = session / 'motions/smplx.npz', session / 'cameras/poses.npz'
    assert sha(motion) == view['source']['motion_sha256']
    assert sha(cameras) == view['source']['camera_pose_sha256']
    with np.load(motion, allow_pickle=False) as official:
        assert official['valid'][index]
        official_spine = official['body_pose'][index].reshape(21, 3)[pose_ids]
    with np.load(cameras, allow_pickle=False) as capture:
        world_from_left = capture['T_world_left_eye'][FRAME].astype(float)
    fixed_rot = world_from_left[:3, :3].T @ basis

    model, _ = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(layer.faces, np.int32)
    rest = (layer.J_regressor @ layer.v_template).numpy()
    parents = layer.parents.numpy()
    regions = torso.chest_abdomen(layer.v_template.numpy(), rest)
    labels = ('chest', 'abdomen')
    meshes, results = [], {}

    def measure(pose, joints, vertices, root):
        rotations, _ = torso.fk(Rotation.from_rotvec(pose[:21]).as_matrix(), root, rest, parents)
        local = prominence(vertices, joints, rotations, regions)
        forward = [(vertices[regions[name]] - joints[0]) @ fixed_rot[:, 2] for name in labels]
        pitch = torso_pitch(joints @ fixed_rot)
        return dict(
            segment_local_front_p95_mm=dict(zip(labels, local)),
            fixed_view_front_from_pelvis_p95_mm={
                name: float(np.percentile(points, 95) * 1000)
                for name, points in zip(labels, forward)
            },
            spine1_to_neck_axis_deg=pitch[0],
            neck_to_head_axis_deg=pitch[1],
        )

    for label, (pose, pack) in originals.items():
        assert digest(pose) == receipts[label]['pose_sha256']
        assert not np.any(pack['betas'])
        changed = pose.copy()
        changed[pose_ids] = official_spine
        assert np.array_equal(np.flatnonzero(np.any(changed != pose, axis=1)), pose_ids)
        root = (Rotation.from_rotvec(pose[21])
                * Rotation.from_rotvec(pack['global0'].reshape(3))).as_matrix()
        before_v, before_j = src.mesh(layer, pose, pack)
        after_v, after_j = src.mesh(layer, changed, pack)
        leg_drift = np.linalg.norm(after_j[LOWER_BODY] - before_j[LOWER_BODY], axis=1)
        assert leg_drift.max() < 1e-6
        before = measure(pose, before_j, before_v, root)
        after = measure(changed, after_j, after_v, root)
        for vertices in (before_v, after_v):
            meshes.append(vertices @ fixed_rot + world_from_left[:3, 3] @ basis - origin)
        rotation_diff = Rotation.from_rotvec(changed[pose_ids]) * Rotation.from_rotvec(pose[pose_ids]).inv()
        results[label] = dict(
            original_pose_sha256=digest(pose), spine_swap_pose_sha256=digest(changed),
            changed_body_pose_rows=pose_ids.tolist(),
            max_pelvis_and_leg_joint_shift_mm=float(leg_drift.max() * 1000),
            shoulder_center_shift_mm=(1000 * np.linalg.norm(after_j[16:18] - before_j[16:18], axis=1)).tolist(),
            wrist_center_shift_mm=(1000 * np.linalg.norm(after_j[20:22] - before_j[20:22], axis=1)).tolist(),
            spine_local_rotation_difference_deg=np.rad2deg(rotation_diff.magnitude()).tolist(),
            before=before, after=after,
            delta_mm={measure: {name: after[measure][name] - before[measure][name] for name in labels}
                      for measure in ('segment_local_front_p95_mm', 'fixed_view_front_from_pelvis_p95_mm')},
        )

    scale = float(view['floor']['scale_px_per_m'])
    titles = ('Sapiens2 v10h', 'Sapiens2 v10h + official spine',
              'Official 2D v10h', 'Official 2D v10h + official spine')
    panels = [profile(vertices, faces, title, scale) for vertices, title in zip(meshes, titles)]
    grid = np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:])))
    picture = out / 'robo0216_spine_swap.jpg'
    assert not picture.exists()
    assert cv2.imwrite(str(picture), grid, [cv2.IMWRITE_JPEG_QUALITY, 94])
    result = dict(
        frame=FRAME, clip_s=direct_receipt['projection']['clip_time_s'], reference_index=index,
        changed_joints=dict(zip(SPINE_NAMES, joint_ids)), betas=view['beta'],
        view=dict(scale_px_per_m=scale, basis=basis.tolist(), origin_in_view_m=origin.tolist()),
        input_sha256=dict(sapiens2_archive=sha(baseline_archive), official_2d_archive=sha(direct_archive),
                          official_motion=sha(motion), official_camera_poses=sha(cameras), display_receipt=sha(saved)),
        variants=results,
        picture=dict(path=str(picture.relative_to(ROOT)), sha256=sha(picture), size=list(grid.shape[:2][::-1])),
    )
    write(out / 'results.json', result)
    for label, values in results.items():
        print(label, values['delta_mm'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    run(args.output.resolve())
