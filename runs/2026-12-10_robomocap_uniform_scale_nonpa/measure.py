"""Score the two fixed-pelvis size variants from the frame 216 still."""
import argparse
import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
STILL_SCRIPT = ROOT / 'runs/2026-12-10_robomocap_uniform_scale_still/render.py'
spec = importlib.util.spec_from_file_location('robo_uniform_scale_still', STILL_SCRIPT)
still_render = importlib.util.module_from_spec(spec)
spec.loader.exec_module(still_render)
FRAME, SOURCE = still_render.FRAME, still_render.SOURCE
from egosmplx_pipeline.io import read, sha, write

sys.path.insert(0, str(SOURCE))
from score_window import JOINTS, references


def measure(output):
    still = read(ROOT / 'outputs/robomocap_uniform_scale_still_20261210/result.json')
    assert still['frame'] == FRAME and still['root_pelvis_shift_mm'] == 0
    assert sha(ROOT / still['picture']['path']) == still['picture']['sha256']
    factor = still['factor']

    window = read(SOURCE / 'window.json')
    frame = next(row for row in window['pairs'] if row['left_frame'] == FRAME)
    key = frame['pair']
    pose_path = SOURCE / 'poses' / f'{key}.npz'
    with np.load(pose_path, allow_pickle=False) as archive:
        pose = archive['pose']
        pack = {name: archive[name] for name in ('betas', 'global0')}
    assert not np.any(pack['betas'])
    digest = hashlib.sha256(pose.tobytes()).hexdigest()
    assert sha(pose_path) == still['archive_sha256']['pose']
    assert digest == still['archive_sha256']['pose_bytes']

    comparison = read(SOURCE / 'comparison.json')
    previous = next(row for row in comparison['rows'] if row['frame'] == FRAME)
    prediction = read(SOURCE / 'rows' / f'{key}.json')
    assert digest == prediction['pose_sha256'] == previous['pose_sha256']
    names = comparison['joint_names']
    ids = [JOINTS[name] for name in names]

    audit = still_render.load(
        'robo_uniform_scale_model',
        ROOT / 'runs/2026-12-09_robomocap_silhouette_diagnosis/audit_robo.py',
    )
    model, _ = audit.src.v3.ref.common.setup_model()
    _, joints = audit.src.mesh(model.layer['neutral'].eval(), pose, pack)
    joints = joints.astype(float)
    np.testing.assert_allclose(joints[ids], prediction['joints_left_m'], rtol=0, atol=2e-6)
    pelvis = joints[0]
    resized = pelvis + factor * (joints - pelvis)
    np.testing.assert_array_equal(resized[0], pelvis)

    session = SOURCE / window['session']
    track = session / 'cameras/poses.npz'
    assert sha(track) == still['archive_sha256']['camera_track']
    views, valid, delta, indices, metadata = references(ROOT, session, [frame], range(22))
    assert valid[0] and indices[0] == previous['reference_index']
    target = views[0][0]
    errors = [np.linalg.norm(points[ids] - target[ids], axis=1) * 1000 for points in (joints, resized)]
    np.testing.assert_allclose(errors[0], previous['joints_mm'], rtol=0, atol=0.003)
    before, after = (float(values.mean()) for values in errors)
    execution_head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    write(output, dict(
        frame=FRAME, clip_s=still['clip_s'], scoring_camera='left', alignment='none',
        uniform_factor=factor, root_pelvis_shift_mm=0., neutral_betas=pack['betas'].tolist(),
        joint_names=names, unscaled_mpjpe_mm=before, scaled_mpjpe_mm=after,
        scaled_minus_unscaled_mm=after-before, archived_unscaled_mpjpe_mm=previous['mpjpe_mm'],
        pelvis_error_mm=float(np.linalg.norm(pelvis-target[0])*1000),
        pelvis_depth_error_mm=float((pelvis-target[0])[2]*1000),
        joint_errors_mm=dict(zip(names, [dict(unscaled=float(a), scaled=float(b))
                                        for a, b in zip(*errors)])),
        reference_index=int(indices[0]), reference_delta_ms=float(delta[0]),
        reference_inputs=dict(motion_sha256=sha(session / 'motions/smplx.npz'),
                              camera_track_sha256=sha(track), **metadata),
        pose_sha256=digest, pose_archive_sha256=sha(pose_path), still_sha256=still['picture']['sha256'],
        published_input_revision='76cd3ddd5cc762f614df805637829be4109beb9a',
        execution_head=execution_head, execution_worktree_dirty=True,
    ))
    print(f'Frame {FRAME} left non-PA MPJPE (mm): {before:.6f} -> {after:.6f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    measure(args.output)
