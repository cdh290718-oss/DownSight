"""Encode the aligned camera images, or make both views of the final mesh."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import cv2
import numpy as np

from paths_local import REAL, REFERENCE, ROOT, SIDES, SOURCE, WORK, cameras, read, sha, write

sys.path.insert(0, str(ROOT/'runs/2026-12-03_video003_v9h_standing_rerender'))
sys.path.insert(1, str(REFERENCE))
import rerender as ref

ENCODE = ROOT/'runs/2026-12-02_video003_standing_projection/project_clip.py'
FRONT_ENCODER = ROOT/'runs/2026-12-02_video003_v8h_temporal/encode.py'
BINS = Path(read(ROOT/'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent


def photos_for(row):
    photos = []
    for side in SIDES:
        path = WORK/'all/images'/f"{row['pair']}_{side}.png"
        assert sha(path) == row['views'][side]['frame']
        image = cv2.imread(str(path))
        assert image is not None and image.shape == (720, 1280, 3)
        photos.append(image)
    return photos


def save_stereo(folder, key, eyes):
    path = WORK/folder/(key+'.png')
    assert cv2.imwrite(str(path), np.hstack(eyes), [cv2.IMWRITE_PNG_COMPRESSION, 1])


def original(rows, video, ticks):
    (WORK/'raw').mkdir(exist_ok=True)

    def pair(row):
        save_stereo('raw', row['pair'], photos_for(row))

    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, _ in enumerate(pool.map(pair, rows), 1):
            if i % 200 == 0:
                print('Paired source', i, flush=True)
    result = video.stereo_encode(BINS, 'video004_synced_original', 'raw', [r['pair'] for r in rows], ticks)
    write(WORK/'original.json', result)
    print('Verified synced original', flush=True)



def load_track(rows):
    poses, roots, headings, betas, statuses = [], [], [], [], []
    for i, row in enumerate(rows):
        path = WORK/f'b{i//20*20:04d}'/'poses'/(row['pair']+'.npy')
        receipt = read(path.with_suffix('.json'))
        assert receipt['frame'] == row['pair'] and sha(path) == receipt['v9h_sha256']
        pose = np.load(path)
        roots.append(ref.src.mat(pose[21]) @ ref.src.mat(np.asarray(receipt['global0'])))
        poses.append(pose)
        headings.append(receipt['heading'])
        betas.append(receipt['betas'])
        statuses.append(receipt['status'])
    assert np.allclose(betas, betas[0])
    return np.stack(poses), np.stack(roots), np.asarray(headings), np.asarray(betas[0]), statuses


def render(rows, video, ticks):
    from collections import Counter

    torso, floor, src = ref.torso, ref.floor, ref.src
    torso.old.arm_job.early.torch.set_num_threads(1)
    floor.SCALE = 225
    model, _ = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face, np.int32)
    patches = np.asarray(read(floor.PATCHES)['neutral_sole_vertex_patches'])
    parents = layer.parents.numpy()
    rest = (layer.J_regressor@layer.v_template).numpy()
    means = layer.pose_mean.numpy().reshape(-1, 3)[25:]
    t = ticks / 60000
    poses, roots, headings, betas, statuses = load_track(rows)
    smoothed, rootvec, view, *_ = torso.old.smooth_poses(
        poses, roots, headings, parents, means, torso.old.time_weights(t))
    bases, origins, axes = ref.floor_tracks(layer, smoothed, rootvec, view, betas, patches, floor.floor_frame)
    stabilized = ref.stabilize_torso(smoothed, ref.model_rot(rootvec), bases, axes, rest, parents)
    body, root, target, reference_frame = ref.standing_track(
        layer, stabilized, rootvec, bases, origins, rest, parents, betas, patches)
    body, root = ref.post_filter(body, root, root, parents, means, t, .060)
    rootvec_final = ref.rotvec(root)
    print('Computed final 60 ms pose track', flush=True)

    proj = torso.old.arm_job.proj
    calibration = read(REAL/'evidence/calibration.json')
    paths = cameras()
    assert [sha(p) for p in paths] == calibration['converted']
    transforms = [np.eye(4), np.asarray(calibration['T'])]
    grids = [proj.units_by_eye(m, read(p), (1280, 720)) for m, p in zip(transforms, paths)]
    parts = proj.groups(layer, faces)
    classes = np.zeros(len(faces), np.uint8)
    for i, category in enumerate(('head', 'L_hand', 'R_hand'), 1):
        classes[parts == category] = i
    for folder in ('frames', 'mesh'):
        (WORK/folder).mkdir(exist_ok=True)

    def frame_data(i):
        display, joints = src.mesh(layer, body[i], dict(global0=rootvec_final[i], betas=betas))
        shift = np.zeros(3)
        shift[[0, 2]] = target-display[patches].mean(axis=(0, 1, 2))[[0, 2]]
        shift[1] = -display[:, 1].min()
        display = display + shift
        mesh_before, _ = src.mesh(layer, stabilized[i], dict(global0=rootvec[i], betas=betas))
        basis, origin = bases[i], origins[i]
        height = np.min((mesh_before-origin) @ basis[:, 1])
        translation = origin + height*basis[:, 1]
        vertices = display @ basis.T + translation
        assert np.max(np.abs((vertices-translation) @ basis-display)) < 1e-10
        return rows[i], display, vertices, joints[:22]+shift, display[patches].mean(axis=(1, 2))

    def draw(item):
        row, display, vertices, joints, feet = item
        key = row['pair']
        path = WORK/'frames'/(key+'.jpg')
        panel = torso.render_panel(display, faces, patches, 'Standing gesture')
        assert cv2.imwrite(str(path), panel, [cv2.IMWRITE_JPEG_QUALITY, 94])
        scene = proj.make_scene(vertices, faces)
        overlays, counts = zip(*(proj.mesh_overlay(scene, len(faces), classes, photo, grid)
                                 for photo, grid in zip(photos_for(row), grids)))
        save_stereo('mesh', key, overlays)
        return joints, feet, float(abs(display[:, 1].min())), [[c[name] for name in proj.CATEGORIES] for c in counts]

    measurements = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for first in range(0, len(rows), 24):
            data = [frame_data(i) for i in range(first, min(len(rows), first+24))]
            measurements.extend(pool.map(draw, data))
            if first % 120 == 0 or len(measurements) == len(rows):
                print('Rendered', len(measurements), 'of', len(rows), flush=True)
    keys = [r['pair'] for r in rows]
    encoder = torso.module('front_side_video_helpers', FRONT_ENCODER)
    encoder.OUT = WORK
    paths = [WORK/'frames'/(key+'.jpg') for key in keys]
    front = encoder.encode(BINS, 'video004_v9h_standing_smoother', paths, ticks, video.END)
    print('Verified standing video', flush=True)
    mesh = video.stereo_encode(BINS, 'video004_v9h_smoother_mesh_stereo', 'mesh', keys, ticks)
    print('Verified projection video', flush=True)
    joints, feet, clearances, coverage = zip(*measurements)
    palms = np.stack([torso.fk(local, r, rest, parents)[0][20:22]
                      for local, r in zip(ref.model_rot(body[:, :21]), root)])
    write(WORK/'rendered.json', dict(standing=front, projection=mesh,
          standing_reference=keys[reference_frame], first_sigma_ms=torso.old.SIGMA*1000, final_sigma_ms=60,
          max_floor_clearance_mm=1000*max(clearances), selection_status=dict(Counter(statuses)),
          motion=ref.measurements(np.stack(joints), np.stack(feet), palms, t),
          camera_sha256=calibration['converted'], mesh_category_names=proj.CATEGORIES,
          mean_pixels_per_category_by_eye=np.mean(coverage, axis=0).tolist(), exit_status=0))


def audit(rows, video, ticks):
    raw = read(WORK/'original.json')
    rendered = read(WORK/'rendered.json')
    videos = {key: rendered[key] for key in ('standing', 'projection')}
    videos['original'] = raw
    sample = int(np.argmin(abs(ticks-12*60000)))
    check_indices = sorted({0, len(rows)//3, len(rows)//2, sample, len(rows)-1})
    for name, folder, ext in [('original', 'raw', 'png'), ('projection', 'mesh', 'png'),
                              ('standing', 'frames', 'jpg')]:
        entry = videos[name]
        movie = ROOT/entry['path']
        info = video.probe(BINS, movie)
        stream = info['streams'][0]
        assert sha(movie) == entry['sha256'] and entry['decode_exit_status'] == 0
        assert [f['pts'] for f in info['frames']] == ticks.tolist()
        assert stream['duration_ts'] == video.END and stream['time_base'] == '1/60000'
        assert (stream['width'], stream['height']) == ((860, 582) if name == 'standing' else (2560, 720))
        cap = cv2.VideoCapture(str(movie))
        samples = {}
        for i in check_indices:
            key = rows[i]['pair']
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, decoded = cap.read()
            source = cv2.imread(str(WORK/folder/f'{key}.{ext}'))
            assert ok and decoded.shape == source.shape
            error = float(np.mean(cv2.absdiff(decoded, source)))
            assert error < 8., (name, key, error)
            samples[key] = error
        cap.release()
        entry['decoded_sample_mean_abs_error_bgr'] = samples
    key = rows[sample]['pair']
    still = WORK/'mesh'/(key+'.png')
    pose_receipt = read(WORK/f'b{sample//20*20:04d}'/'poses'/(key+'.json'))
    verification = dict(videos=videos, exact_pts_all_videos=True, frames=len(rows),
                        duration_s=video.END/60000, screenshot=dict(path=str(still.relative_to(ROOT)),
                        sha256=sha(still), seconds=int(ticks[sample])/60000,
                        source_pose_selection=pose_receipt['status']), exit_status=0)
    write(WORK/'verification.json', verification)
    write(SOURCE/'evidence/video.json', verification)
    write(SOURCE/'evidence/rendered.json', {k:v for k,v in rendered.items() if k not in ('standing', 'projection')})
    update_report(verification, rendered)
    print('Verified common timeline and comparison still', flush=True)


def update_report(result, rendered):
    report = SOURCE/'report.md'
    text = report.read_text().split('全片拟合和平滑成片仍在运行。', 1)[0].split('正侧面渲染和双目投影均已完成。', 1)[0]
    sample = result['screenshot']
    text += (
        '正侧面渲染和双目投影均已完成。'
        f"两个成片使用同一个最终网格序列，首段平滑为 {rendered['first_sigma_ms']:g} ms，"
        f"站姿和脚底对齐后再应用 {rendered['final_sigma_ms']:g} ms 高斯时序平滑。"
        f"三支成片全片逐帧共用同一时间戳，均完整解码。投影抽帧时间为 {sample['seconds']:.5f} 秒。"
        '[成片和截图摘要](evidence/video.json) · [拟合状态、接地和运动](evidence/rendered.json)\n\n'
        '沿用指定版本的全片站姿约束，压低骨盆、下肢和躯干姿态变化。'
        '如果实拍动作包含明显屈膝或弯腰，正侧面和叠加中的动作幅度都会随之缩小。'
        '用四对归档抽样验证了处理入口，最终成片核验覆盖整条时间轴。\n')
    pending = report.with_suffix('.pending')
    pending.write_text(text)
    pending.replace(report)


def main():
    cv2.setNumThreads(1)
    manifest = WORK/'all/evidence/frames.json'
    source = read(WORK/'source.json')
    assert sha(manifest) == source['frame_manifest_sha256']
    rows = read(manifest)
    ticks = np.array([r['pts_ticks'] for r in rows], dtype=np.int64)
    assert len(rows) == source['output_count'] and np.all(np.diff(ticks) > 0)
    video = ref.torso.module('stereo_video_helpers', ENCODE)
    video.OUT, video.END = WORK, source['pts_end_ticks']
    stage = sys.argv[1]
    if stage == 'raw':
        original(rows, video, ticks)
    elif stage == 'render':
        render(rows, video, ticks)
    elif stage == 'audit':
        audit(rows, video, ticks)
    else:
        raise ValueError(stage)


if __name__ == '__main__':
    main()
