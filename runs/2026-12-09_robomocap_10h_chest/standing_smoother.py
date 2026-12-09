"""Run the Video 004 standing presentation on the verified RoboMoCap track."""

import argparse
import hashlib
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import torch

from egosmplx_pipeline.io import read, sha, write


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def axis_variation(axes):
    direction = axes.mean(axis=0)
    direction /= np.linalg.norm(direction)
    angles = np.rad2deg(np.arccos(np.clip(axes @ direction, -1, 1)))
    return dict(rms_deg=float(np.sqrt(np.mean(angles**2))), p95_deg=float(np.percentile(angles, 95)))


def run(root, source, output):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    ref_file = root / 'runs/2026-12-03_video003_v9h_standing_rerender/rerender.py'
    encoder_file = root / 'runs/2026-12-02_video003_v8h_temporal/encode.py'
    presentation_file = root / 'runs/2026-12-08_video004_v9h_smoother/presentation.py'
    ref = load('standing_reference', ref_file)
    encoder = load('standing_encoder', encoder_file)
    encoder.OUT = output
    torso, floor, src = ref.torso, ref.floor, ref.src
    floor.SCALE = 225
    model, _ = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face, np.int32)
    patches = np.asarray(read(floor.PATCHES)['neutral_sole_vertex_patches'])
    parents = layer.parents.numpy()
    rest = (layer.J_regressor @ layer.v_template).numpy()
    means = layer.pose_mean.numpy().reshape(-1, 3)[25:]

    track = source / 'smoothing_20261209/verified_poses.npz'
    with np.load(track, allow_pickle=False) as data:
        poses, global0, betas, timestamps, frames, heading_delta, digests = [data[n] for n in (
            'pose', 'global0', 'betas', 'times', 'frames', 'heading_delta', 'pose_sha256')]
    baseline = read(source / 'comparison.json')['rows']
    assert [row['frame'] for row in baseline] == frames.tolist() == list(range(149, 239))
    assert digests.tolist() == [row['pose_sha256'] for row in baseline]
    assert digests.tolist() == [hashlib.sha256(pose.tobytes()).hexdigest() for pose in poses]
    assert np.array_equal(timestamps, [row['timestamp_s'] for row in baseline]) and np.allclose(betas, betas[0])
    betas = betas[0]
    ticks = np.rint((timestamps - timestamps[0]) * 60000).astype(np.int64)
    t = ticks / 60000
    end = 3 * 60000
    old = torso.old
    assert old.SIGMA == .045
    root0 = ref.model_rot(global0.reshape(len(poses), 3))
    roots = ref.model_rot(poses[:, 21]) @ root0
    headings = ref.model_rot(heading_delta) @ root0

    smooth, rootvec, view, *_ = old.smooth_poses(poses, roots, headings, parents, means, old.time_weights(t))
    bases, origins, axes = ref.floor_tracks(layer, smooth, rootvec, view, betas, patches, floor.floor_frame)
    stabilized = ref.stabilize_torso(smooth, ref.model_rot(rootvec), bases, axes, rest, parents)
    standing, roots, target, fixed_frame = ref.standing_track(layer, stabilized, rootvec, bases, origins,
                                                             rest, parents, betas, patches)
    final, roots = ref.post_filter(standing, roots, roots, parents, means, t, .060)
    final_rootvec = ref.rotvec(roots)

    folder = output / 'frames'
    folder.mkdir()
    paths, chest_stabilized, chest_final, joints, feet, clearances = [], [], [], [], [], []
    for i, frame in enumerate(frames):
        _, upper = src.mesh(layer, stabilized[i], dict(global0=rootvec[i], betas=betas))
        chest_stabilized.append(torso.unit((upper[12] - upper[3]) @ bases[i]))
        vertices, j = src.mesh(layer, final[i], dict(global0=final_rootvec[i], betas=betas))
        chest_final.append(torso.unit(j[12] - j[3]))
        shift = np.zeros(3)
        shift[[0, 2]] = target - vertices[patches].mean(axis=(0, 1, 2))[[0, 2]]
        shift[1] = -vertices[:, 1].min()
        display = vertices + shift
        joints.append(j[:22] + shift)
        feet.append(display[patches].mean(axis=(1, 2)))
        clearances.append(abs(display[:, 1].min()))
        image = torso.render_panel(display, faces, patches, 'Standing gesture')
        path = folder / f'robo{frame:04d}.jpg'
        if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 94]):
            raise OSError(f'Could not write frame {frame}')
        paths.append(path)

    bin_dir = Path(read(root / 'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    name = 'robomocap_v10h_standing_smoother'
    video = encoder.encode(bin_dir, name, paths, ticks, end)
    palms = np.stack([torso.fk(local, r, rest, parents)[0][20:22]
                      for local, r in zip(ref.model_rot(final[:, :21]), roots)])
    metrics = ref.measurements(np.stack(joints), np.stack(feet), palms, t)
    preview = cv2.imread(str(paths[67]))
    assert cv2.imwrite(str(output / (name + '.jpg')), preview, [cv2.IMWRITE_JPEG_QUALITY, 94])
    write(output / 'chest_evidence.json', dict(
        frames=frames.tolist(), video=video, timing_ticks=ticks.tolist(), presentation_sigma_ms=[45, 60],
        chest_axis_variation=dict(after_first_filter=axis_variation(axes),
                                  after_chest_stabilization=axis_variation(np.stack(chest_stabilized)),
                                  final_display=axis_variation(np.stack(chest_final))),
        chest_axis_joints=['spine1', 'neck'],
        torso_rotation_gain=torso.GAIN, torso_lean_gain=torso.LEAN_GAIN, standing_mix_fractions=ref.standing.FRACTION,
        standing_reference_frame=int(frames[fixed_frame]), max_floor_clearance_mm=1000 * max(clearances),
        display_motion=metrics, verified_source_pose_count=len(frames), verified_source_pose_sha256=sha(track),
        reference_source_sha256={str(p.relative_to(root)): sha(p) for p in (ref_file, encoder_file, presentation_file)},
        preview=dict(frame=int(frames[67]), sha256=sha(output / (name + '.jpg')))))
    print(f'Encoded and verified {name} over {len(frames)} frames', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repository', 'source', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.repository, args.source, args.output)
