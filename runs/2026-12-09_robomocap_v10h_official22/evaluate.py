"""Score two projected-joint v10h fits against the same RoboMoCap frame."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from egosmplx_pipeline import golden_d_views as display
from egosmplx_pipeline.io import read, sha, write
ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


projection_source = load('robo22_projection', Path(__file__).with_name('prepare.py'))
ARCHIVE, TWELVE = projection_source.ARCHIVE, projection_source.TWELVE
signed_fisheye = projection_source.signed_fisheye


def labeled_view(vertices, faces, label, scale, side=False):
    points = vertices @ display.SIDE if side else vertices
    body = display.panel(points, faces, scale)
    bar = np.full((34, display.W, 3), 42, np.uint8)
    text = label + (' / Side' if side else ' / Front')
    cv2.putText(bar, text, (15, 23), cv2.FONT_HERSHEY_SIMPLEX, .55,
                (246, 246, 246), 1, cv2.LINE_AA)
    return np.vstack((bar, body))


def evaluate(out):
    sys.path.insert(0, str(out))
    from score_window import JOINTS, align, knee_angles, references
    import run_v10h as adapter

    proof = read(out / 'projection_evidence.json')
    projection = proof
    window = read(out / 'window.json')
    pair, = window['pairs']
    frame = pair['left_frame']
    key = pair['pair']
    session = ARCHIVE / window['session']
    target_views, valid, delta, ids, _ = references(ROOT, session, [pair], list(range(22)))
    assert valid[0] and int(ids[0]) == projection['reference_index']
    assert np.isclose(delta[0], projection['reference_delta_ms'])
    target = target_views[0][0]
    score12 = [JOINTS[name] for name in projection['joint_names']]
    assert len(score12) == 12
    added = [i for i in range(22) if i not in score12]

    standard_path = ROOT / 'runs/2026-12-09_robomocap_official_pose_standard_shape/render.py'
    standard = load('gold22_standard', standard_path)
    reference_row = next(row for row in read(ARCHIVE / 'comparison.json')['rows'] if row['frame'] == frame)
    assert reference_row['reference_index'] == int(ids[0])
    target_v, target_j, target_faces, _, _, target_proof = standard.standard_motion(
        session, [reference_row], [frame],
    )
    fixed_ref = ROOT / 'outputs/robomocap_official_pose_standard_shape_20261209/verification.json'
    view = read(fixed_ref)['floor']
    basis, origin = np.asarray(view['basis']), np.asarray(view['origin_in_view_m'])
    with np.load(session / 'cameras/poses.npz', allow_pickle=False) as archive:
        left_to_world = archive['T_world_left_eye'][frame].astype(float)
    r, t = left_to_world[:3, :3], left_to_world[:3, 3]
    assert np.isclose(np.linalg.det(basis), 1.)

    _, legacy = adapter.pipeline(ROOT, out)
    source = legacy.arm_modules().src
    model, _ = source.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face, np.int32)
    assert np.array_equal(faces, target_faces)
    prepared, = read(out / 'body/0/prepared.json')['items']
    obs = sorted(prepared['points'], key=lambda p: p['native_index'])
    assert [p['native_index'] for p in obs] == list(range(22))
    assert all(all(p['valid']) for p in obs)
    wanted_xy = np.array([p['xy'] for p in obs]).transpose(1, 0, 2)
    right = np.asarray(pair['left_to_right'])
    cameras = [read(out / f'camera_{s}.json') for s in ('left', 'right')]

    def head_pitch(joint_world):
        neck_to_head = (joint_world[15] - joint_world[12]) @ basis
        return float(np.rad2deg(np.arctan2(neck_to_head[2], neck_to_head[1])))

    renders, metrics = [], {}
    for label, archive in (('official_12_points', TWELVE), ('official_22_points', out)):
        with np.load(archive / 'pose.npz', allow_pickle=False) as saved:
            pose = saved['pose']
            pack = {name: saved[name] for name in ('global0', 'betas')}
        assert not np.any(pack['betas'])
        receipt = read(archive / 'rows' / f'{key}.json')
        assert hashlib.sha256(pose.tobytes()).hexdigest() == receipt['pose_sha256']
        vertices, joints = source.mesh(layer, pose, pack)
        xyz = joints[:22].astype(float)
        np.testing.assert_allclose(xyz[score12], receipt['joints_left_m'], atol=2e-6, rtol=0)
        by_joint = np.linalg.norm(xyz - target, axis=1) * 1000
        pa12 = np.linalg.norm(align(xyz[score12], target[score12]) - target[score12], axis=1) * 1000
        pa22 = np.linalg.norm(align(xyz, target) - target, axis=1) * 1000
        candidates = (xyz, xyz @ right[:3, :3].T + right[:3, 3])
        projection_and_angles = [signed_fisheye(points, camera) for points, camera in zip(candidates, cameras)]
        px = np.linalg.norm(np.asarray([points for points, _ in projection_and_angles]) - wanted_xy, axis=-1)
        metrics[label] = dict(
            mpjpe_12_mm=float(by_joint[score12].mean()), pa_mpjpe_12_mm=float(pa12.mean()),
            mpjpe_22_mm=float(by_joint.mean()), pa_mpjpe_22_mm=float(pa22.mean()),
            added_10_mpjpe_mm=float(by_joint[added].mean()),
            joint_error_mm=dict(zip(proof['official_joint_names'], by_joint.tolist())),
            added_10_reprojection_rmse_px=float(np.sqrt(np.mean(px[:, added]**2))),
            reprojection_22_rmse_px=float(np.sqrt(np.mean(px**2))),
            head_reprojection_px=px[:, 15].tolist(),
            head_axis_pitch_deg=head_pitch(xyz @ r.T + t),
            right_knee_deg=knee_angles(xyz[score12], projection['joint_names'])['R'],
            local_neck_head_axis_angle_rad=pose[[11,14]].tolist(),
            pose_sha256=receipt['pose_sha256'], v10h_status=receipt['status'],
            matched_hands=receipt['matched'],
        )
        renders.append((vertices @ r.T + t) @ basis - origin)
    reference_pitch = head_pitch(target_j[0])
    renders.append(target_v[0] @ basis - origin)
    captions = ('v10h / Official 12 points', 'v10h / Official 22 points', 'Full official pose')
    scale = view['scale_px_per_m']
    rows = [np.hstack([labeled_view(v, faces, label, scale, side) for v, label in zip(renders, captions)])
            for side in (False, True)]
    image = out / 'robo0216_v10h_12_vs_22.jpg'
    assert not image.exists()
    assert cv2.imwrite(str(image), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 94])
    result = dict(
        input=proof, metrics=metrics, official_reference_head_axis_pitch_deg=reference_pitch,
        official_right_knee_deg=knee_angles(target[score12], projection['joint_names'])['R'],
        official_neutral_model_sha256=target_proof['neutral_sha256'],
        same_view_sha256=sha(fixed_ref), selector_sha256=sha(ROOT/'runss/2026-12-02_golden_d_v9h/fast_cpu.py'),
        image=dict(path=str(image.relative_to(ROOT)), sha256=sha(image)),
    )
    write(out / 'comparison_22.json', result)
    for name, row in metrics.items():
        print(name, {key: row[key] for key in (
            'mpjpe_12_mm', 'mpjpe_22_mm', 'head_axis_pitch_deg', 'right_knee_deg', 'v10h_status')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    evaluate(args.out.resolve())
