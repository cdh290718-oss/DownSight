"""Recreate the frozen v10h poses and pair them with their official RGB frames."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import torch

from egosmplx_pipeline.golden_d_views import render_floor_views
from egosmplx_pipeline.io import read, sha, write


SIDES = ('left', 'right')


def recover(row, case, key, checkpoints, trial_path, case_index, cases_count, early,
            attach, mesh, rest, model, camera_type, cameras, cfg):
    from fit_arms import elbow_model, mat, rv
    from fast_cpu import select

    choice = row['choice']
    original = case['body']
    if choice is None:
        incoming = attach(original)
    else:
        archive = read(trial_path)
        trial = archive['trials'][choice]
        assert trial['passes']
        mode, restart, step = trial['start'].split('_')
        group = early.MODES.index(mode) * len(early.SEEDS) + int(restart)
        pose = original.copy()
        pose[:23] = checkpoints[step][cases_count * group + case_index]
        for i, side in enumerate(SIDES):
            elbow = elbow_model.Elbow(rest, i)
            angles = elbow.decompose(mat(pose[17 + i]))
            twist = trial['target_twist']
            angles[2] = archive['base']['elbow'][side]['twist_deg'] if twist == 'original' else twist
            pose[17 + i] = rv(elbow.compose(angles))
        incoming = attach(pose)
    if row['status'] in ('unresolved', 'screen_pass', 'v8h_selected'):
        # The released selector returns its input pose unchanged for these statuses.
        final = incoming
    else:
        final, receipt = select(choice, incoming, case=case, matched_hands=row['matched'], model=model,
                                camera_type=camera_type, cameras=cameras, cfg=cfg, mesh=mesh, attach=attach)
        assert receipt['status'] == row['status'], key
    digest = hashlib.sha256(final.tobytes()).hexdigest()
    if digest != row['pose_sha256']:
        raise ValueError(f'{key}: recovered pose hash differs from the scored pose')
    return final, digest


def frames(root, source):
    sys.path.insert(0, str(source))
    from run_v10h import pipeline

    stages, legacy = pipeline(root, source)
    legacy.bind(0)
    stages.handle_unobserved_pixel_groups()
    sys.path.insert(0, str(stages.FAST))
    from collision_cpu import intersections
    from fit_arms import mat, prior

    geometry, arms = sys.modules['geometry_terms'], sys.modules['fit_arms']
    geometry.strict_intersections = arms.strict_intersections = intersections
    legacy.cache_smplx_conversion(geometry)
    inputs = read(source / 'evidence/inputs.json')
    window = read(source / 'window.json')['pairs']
    schedule = {row['pair']: row for row in window}
    hands = read(source / 'evidence/hands.json')['samples']
    count = 0
    for shard in range(inputs['shards']):
        early, cases, _, destination, cfg, camera_files = legacy.bind(shard)
        src = early.src
        model, camera_type = src.v3.ref.common.setup_model()
        layer = model.layer['neutral'].eval()
        rest = (layer.J_regressor @ layer.v_template).numpy().astype(float)
        faces = np.asarray(model.face, np.int32)
        cameras = [camera_type(path) for path in camera_files()]
        means = layer.pose_mean.numpy().reshape(-1, 3)[25:]
        neutral = np.zeros((53, 3), np.float32)
        neutral[23:] = -means
        _, rest_hands = src.mesh(layer, neutral, dict(betas=np.zeros(10), global0=np.zeros(3)))
        with np.load(destination / 'checkpoints.npz', allow_pickle=False) as checkpoints:
            for i, (key, case) in enumerate(cases.items()):
                assert key == window[count]['pair']
                row = read(source / 'rows' / (key + '.json'))
                pack = case['pack']
                sample = hands[key]
                sides = [side for side in SIDES if sample[side]['status'] == 'WiLoR']
                assert sides == row['matched']
                receipts = early.gate.receipts_for_attachment(key, sample)

                def mesh(pose):
                    return src.mesh(layer, pose, pack)

                def attach(pose):
                    if not sides:
                        return pose
                    src.OUT = source
                    world = prior.fk(pose, pack, rest, layer.parents.numpy())[1]
                    return src.attach(pose, layer, means, rest_hands, case['views'], receipts, key, world)[0]

                final, digest = recover(row, case, key, checkpoints, destination / 'v9h' / (key + '_forearm.json'),
                                        i, len(cases), early, attach, mesh, rest, model, camera_type, cameras, cfg)
                vertices, _ = mesh(final)
                heading = mat(case['body'][21]) @ mat(pack['global0'])
                rendered = render_floor_views({'v10h': vertices}, faces, heading)
                image_path = source / 'images' / (key + '_left.png')
                assert sha(image_path) == inputs['cases'][key]['images'][0]
                image = cv2.imread(str(image_path))
                assert image is not None and image.shape == (1080, 1920, 3)
                count += 1
                yield image, rendered, dict(pair=key, frame=schedule[key]['left_frame'],
                                             t_s=schedule[key]['t_s'], pose_sha256=digest)
    assert count == len(window) == 90


def compose(image, rendered, frame):
    combined = np.full((666, 1920, 3), 27, dtype=np.uint8)
    combined[69:609, 25:985] = cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA)
    combined[48:630, 1035:1895] = rendered
    combined[48:630, 1009:1011] = 73
    for label, origin, size, color in (
        ('RoboMoCap official RGB  |  left eye', (25, 32), .8, (242, 242, 242)),
        ('Golden D v10h  |  Original mesh', (1035, 32), .8, (242, 242, 242)),
        ('RoboMoCap (Deshmukh et al.)  |  CC BY 4.0', (25, 637), .52, (198, 198, 198)),
        (f"Source frame {frame['frame']:04d}  |  Mocap time {frame['t_s']:.3f} s",
         (1035, 654), .53, (198, 198, 198)),
    ):
        cv2.putText(combined, label, origin, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)
    return combined


def render(root, source, target):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    settings = read(root / 'outputs/initialization_ablation_20261109/model_paths.json')
    bin_dir = Path(settings['body_python']).parent
    temporary = target / 'robomocap-v10h-comparison.part.mp4'
    video = target / 'robomocap-v10h-comparison.mp4'
    preview = target / 'robomocap-v10h-comparison.jpg'
    command = [str(bin_dir / 'ffmpeg'), '-nostdin', '-hide_banner', '-loglevel', 'error', '-n',
               '-f', 'rawvideo', '-pixel_format', 'bgr24', '-video_size', '1920x666', '-framerate', '30',
               '-i', 'pipe:0', '-an', '-c:v', 'libopenh264', '-b:v', '9M', '-maxrate', '12M',
               '-threads', '4', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temporary)]
    rows = []
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for image, original, frame in frames(root, source):
            comparison = compose(image, original, frame)
            encoder.stdin.write(comparison.tobytes())
            rows.append(frame)
            if frame['frame'] == 213:
                if not cv2.imwrite(str(preview), comparison, [cv2.IMWRITE_JPEG_QUALITY, 93]):
                    raise OSError('Could not write the preview')
            if len(rows) % 15 == 0:
                print(f'Rendered and verified {len(rows)}/90 frames', flush=True)
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise OSError('FFmpeg could not encode the comparison')
    assert [row['frame'] for row in rows] == list(range(149, 239))
    if video.exists():
        raise FileExistsError(video)
    temporary.rename(video)
    raw = subprocess.check_output([str(bin_dir / 'ffprobe'), '-v', 'error', '-count_frames',
                                   '-select_streams', 'v:0', '-show_streams', '-of', 'json', str(video)])
    info = json.loads(raw)['streams'][0]
    assert int(info['nb_read_frames']) == len(rows) and info['avg_frame_rate'] == '30/1'
    assert info['width'] == 1920 and info['height'] == 666 and info['codec_name'] == 'h264'
    assert abs(float(info['duration']) - 3.0) < 1e-5
    write(target / 'render_verification.json', dict(method='golden-d-2d-v10h', rows=rows,
          source_revision=read(source / 'verification.json')['revision'],
          source_comparison_sha256=sha(source / 'comparison.json'),
          video=dict(frames=int(info['nb_read_frames']), fps=30, seconds=float(info['duration']),
                     size=[info['width'], info['height']], codec=info['codec_name'], sha256=sha(video)),
          preview=dict(frame=213, sha256=sha(preview))))
    print('Verified 90 frames at 30 fps', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repository', 'source', 'target'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    render(args.repository, args.source, args.target)
