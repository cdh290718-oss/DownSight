"""Compare wrist-preserving variants of the stabilized RoboMoCap arm sequence."""
import argparse
import importlib.util
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import torch

from egosmplx_pipeline.io import read, sha, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
RUNS = RUN.parent
PRIOR = ROOT / 'outputs/robomocap_arm_temporal_20261210'
SIDE = ('left', 'right')
SIGMA = .035
MAX_STEP_FROM_RAW = np.deg2rad(20.)
OFFSETS_DEG = (0, -45, 45, -90, 90, -135, 135, 180)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def local_filter(raw, matched, times, prior, old):
    """Average only matched wrist estimates with a bounded geodesic correction."""
    weights = prior.normalize(prior.time_kernel(times, SIGMA))
    local = old.model_rot(raw[:, 19:21])
    filtered = raw[:, 19:21].copy()
    for side, observed in enumerate(matched.T):
        support = weights[observed] * observed
        target = old.smooth_rotations(local[:, side:side + 1], prior.normalize(support))[:, 0]
        base = local[observed, side]
        delta = old.rotvec(base.swapaxes(-1, -2) @ target)
        limit = np.minimum(1., MAX_STEP_FROM_RAW / np.maximum(np.linalg.norm(delta, axis=1), 1e-12))
        filtered[observed, side] = old.rotvec(base @ old.model_rot(delta * limit[:, None]))
    return filtered


def statistics(width, zero, step, delta, angle, matched):
    ratio = width / zero
    p95 = lambda v: np.percentile(v, 95, axis=0).tolist()
    widths_below_threshold = ratio < .75
    return dict(wrist_width_p5_mm=np.percentile(width, 5, axis=0).tolist(),
                wrist_width_min_mm=width.min(axis=0).tolist(),
                narrowed_by_quarter_frames=widths_below_threshold.sum(axis=0).tolist(),
                narrowed_by_quarter_matched_frames=(widths_below_threshold & matched).sum(axis=0).tolist(),
                wrist_local_rotation_p95_deg=p95(angle),
                orientation_step_p95_deg=p95(step),
                wrist_orientation_delta_vs_raw_p95_deg=p95(delta),
                wrist_orientation_delta_vs_raw_matched_median_deg=[
                    float(np.median(delta[matched[:, i], i])) for i in range(2)])


def elbow_diameter(vertices, rings):
    values = []
    for a, b, t in rings:
        points = vertices[a] * (1. - t) + vertices[b] * t
        relative = points - points.mean(axis=0)
        area = .5 * np.linalg.norm(np.cross(relative, np.roll(relative, -1, axis=0)).sum(axis=0))
        values.append(2000. * np.sqrt(area / np.pi))
    return values


def transfer_roll(pose, side, axis, angle, old):
    shift = old.model_rot(np.deg2rad(angle) * axis)
    candidate = pose.copy()
    elbow, wrist = 17 + side, 19 + side
    candidate[:, elbow] = old.rotvec(old.model_rot(pose[:, elbow]) @ shift)
    candidate[:, wrist] = old.rotvec(shift.T @ old.model_rot(pose[:, wrist]))
    return candidate


def roll_balance(raw, previous, packs, layer, faces, forearms, audit):
    """Test constant forearm roll changes that preserve the previous world palm rotations."""
    geometry = load('material_sections', RUNS / '2026-11-29_video004_wrist_geometry/audit.py')
    old = audit.torso.old
    template = layer.v_template.numpy()
    rest = (layer.J_regressor @ layer.v_template).numpy()
    axes = [audit.torso.unit(rest[20 + i] - rest[18 + i]) for i in range(2)]
    rings = [[geometry.section(template, faces, rest[18 + i], a, mm) for mm in (-20, 0, 20)]
             for i, a in enumerate(axes)]
    base = previous.copy()
    base[:, 23:] = raw[:, 23:]
    result = base.copy()
    proof = []
    for side, axis in enumerate(axes):
        variants = []
        for offset in OFFSETS_DEG:
            pose = base if offset == 0 else transfer_roll(base, side, axis, offset, old)
            widths, elbow = [], []
            for p, pack in zip(pose, packs):
                v, j = audit.src.mesh(layer, p, pack)
                widths.append(audit.wrist_width(v, j, forearms)[side])
                elbow.append(elbow_diameter(v, rings[side]))
            variants.append(dict(offset_deg=offset, wrist_p5_mm=float(np.percentile(widths, 5)),
                                 wrist_min_mm=float(np.min(widths)),
                                 elbow_p5_mm=np.percentile(elbow, 5, axis=0).tolist(),
                                 wrist_mm=widths, elbow_mm=elbow))
        original = np.asarray(variants[0]['elbow_p5_mm'])
        for variant in variants:
            variant['eligible'] = bool(np.all(np.asarray(variant['elbow_p5_mm']) >= .90 * original))
        choice = max((v for v in variants if v['eligible']), key=lambda v: v['wrist_p5_mm'])
        result = transfer_roll(result, side, axis, choice['offset_deg'], old)
        proof.append(dict(side=SIDE[side], selected_deg=choice['offset_deg'], variants=variants))
        print('Wrist roll search', SIDE[side], choice['offset_deg'], choice['wrist_p5_mm'], flush=True)
    return result, proof


def compare_closeups(out, source, meshes, centers, widths, hand_faces, matched, times, label):
    from detail import draw_in_view, wrist_panel

    cols = ('raw', 'previous', label)
    names = ('Original', 'Previous filter', 'Wrist-preserving')
    picks = np.argmax(widths['raw'] - widths['previous'], axis=0)
    rows = []
    for i, index in enumerate(picks):
        original_v, original_j = meshes['raw'][index], centers['raw'][index]
        _, basis = wrist_panel(original_v, hand_faces[i], original_j, i, '')
        row = []
        for key, title in zip(cols, names):
            width = widths[key][index, i]
            detail = f'{SIDE[i].title()} {times[index]:.2f}s  {title}  {width:.1f} mm'
            row.append(draw_in_view(meshes[key][index], hand_faces[i], centers[key][index, 20 + i], basis, detail))
        rows.append(np.hstack(row))
    target = out / 'wrist_closeups.jpg'
    assert cv2.imwrite(str(target), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 94])
    return dict(path=str(target.relative_to(ROOT)), sha256=sha(target),
                frames=[source[i]['left_frame'] for i in picks],
                clip_time_s=times[picks].tolist(),
                previous_wilor_match=[bool(matched[index, i]) for i, index in enumerate(picks)],
                width_mm={k: [float(widths[k][index, i]) for i, index in enumerate(picks)] for k in cols})


def execute(out, selection):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    sys.path.insert(0, str(RUNS / '2026-12-09_robomocap_silhouette_diagnosis'))
    import audit_robo as audit

    prior = load('arm_temporal', RUNS / '2026-12-10_robomocap_arm_temporal/experiment.py')
    wrist = load('wrist_audit', RUNS / '2026-12-10_robomocap_22_wrist_orientation/compare.py')
    archive = prior.SOURCE
    receipt = read(archive / 'render_verification.json')
    assert sha(prior.SOURCE_VIDEO) == receipt['video']['sha256']
    window = read(archive / 'window.json')
    rows = window['pairs']
    raw, root, beta, matched = prior.read_track(rows, receipt['frames'], read(archive / 'comparison.json')['rows'])
    frame_ids = [r['left_frame'] for r in rows]
    previous_receipt = read(PRIOR / 'verification.json')
    previous_track = PRIOR / 'arm_temporal_pose.npz'
    assert previous_receipt['source_video'] == receipt['video']
    assert sha(previous_track) == previous_receipt['videos']['pose']['sha256']
    with np.load(previous_track, allow_pickle=False) as p:
        previous = p['pose']
        ticks = p['pts']
        assert p['frame_ids'].tolist() == frame_ids and ticks.tolist() == previous_receipt['pts_ticks']
        assert np.array_equal(p['global0'], root) and np.array_equal(p['betas'], beta)
    assert np.array_equal(np.rint((np.array([r['t_s'] for r in rows]) - rows[0]['t_s']) * 60000), ticks)
    times = ticks / 60000.
    camera_path = audit.WORK / window['session'] / 'cameras/poses.npz'
    assert sha(camera_path) == receipt['inputs']['camera_pose_sha256']
    with np.load(camera_path, allow_pickle=False) as c:
        cameras = c['T_world_left_eye'][frame_ids].astype(float)
    camera_rot = cameras[:, None, :3, :3]

    model, _ = audit.src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    parents = layer.parents.numpy()[:22]
    faces = np.asarray(layer.faces, np.int32)
    weights = layer.lbs_weights.numpy()
    forearms = [faces[weights[faces][:, :, [18+i, 20+i]].sum(axis=2).mean(axis=1) >= .65] for i in range(2)]
    hand_ids = [[18+i, 20+i, *range(25+15*i, 40+15*i)] for i in range(2)]
    hand_faces = [faces[weights[faces][:, :, ids].sum(axis=2).mean(axis=1) >= .66] for ids in hand_ids]
    old = audit.torso.old

    raw_orientation = wrist.rotations(raw, root, parents)
    elbow_orientation = wrist.rotations(previous, root, parents)[:, 18:20]
    local = old.rotvec(elbow_orientation.swapaxes(-1, -2) @ raw_orientation[:, 20:22])
    tracks = dict(raw=raw, previous=previous)
    for tag, angles in [('local_hold', raw[:, 19:21]), ('world_hold', local),
                        ('local_short', local_filter(raw, matched, times, prior, old))]:
        candidate = previous.copy()
        candidate[:, 19:21] = angles
        candidate[:, 23:] = raw[:, 23:]
        assert np.array_equal(candidate[:, :19], previous[:, :19])
        assert np.array_equal(candidate[:, 21:23], previous[:, 21:23])
        tracks[tag] = candidate
    np.testing.assert_allclose(wrist.rotations(tracks['world_hold'], root, parents)[:, 20:22],
                               raw_orientation[:, 20:22], atol=1e-6)
    original = camera_rot @ raw_orientation
    packs = [dict(global0=g, betas=b) for g, b in zip(root, beta)]
    tracks['roll_balance'], roll_proof = roll_balance(raw, previous, packs, layer, faces, forearms, audit)
    np.testing.assert_allclose(wrist.rotations(tracks['roll_balance'], root, parents)[:, 20:22],
                               wrist.rotations(previous, root, parents)[:, 20:22], atol=1e-6)
    meshes, centers, widths, summary, evidence = {}, {}, {}, {}, {}
    for tag, pose in tracks.items():
        track = [audit.src.mesh(layer, p, pack) for p, pack in zip(pose, packs)]
        meshes[tag], centers[tag] = (np.stack(items) for items in zip(*track))
        if tag not in ('raw', 'previous'):
            np.testing.assert_allclose(centers[tag][:, :22], centers['previous'][:, :22], atol=1e-6)
        widths[tag] = np.asarray([audit.wrist_width(v, j, forearms) for v, j in track])
        if tag in ('raw', 'previous'):
            control = pose.copy()
            control[:, 19:21] = 0.
            zeros = np.asarray([audit.wrist_width(*audit.src.mesh(layer, p, pack), forearms)
                                for p, pack in zip(control, packs)])
            if tag == 'previous':
                stabilized_zeros = zeros
        else:
            zeros = stabilized_zeros
        orientation = camera_rot @ wrist.rotations(pose, root, parents)
        step = wrist.angle(orientation[:-1, 18:22], orientation[1:, 18:22])
        delta = wrist.angle(orientation[:, 20:22], original[:, 20:22])
        angles = np.rad2deg(np.linalg.norm(old.rotvec(old.model_rot(pose[:, 19:21])), axis=2))
        summary[tag] = statistics(widths[tag], zeros, step, delta, angles, matched)
        evidence[tag] = dict(wrist_width_mm=widths[tag].tolist(), zero_rotation_wrist_width_mm=zeros.tolist(),
                             orientation_step_deg=step.tolist(), wrist_delta_vs_raw_deg=delta.tolist(),
                             local_wrist_angle_deg=angles.tolist())
        print(tag, summary[tag], flush=True)

    videos, closeup = {}, None
    if selection:
        encoder = load('encoder', RUNS / '2026-12-02_video003_v8h_temporal/encode.py')
        bins = Path(read(ROOT / 'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
        raw_video = encoder.probe(bins, prior.SOURCE_VIDEO)
        assert [f['pts'] for f in raw_video['frames']] == ticks.tolist()
        end = raw_video['streams'][0]['duration_ts']
        assert raw_video['streams'] == [receipt['video']['stream']]
        videos, _ = prior.render(out, meshes[selection], faces, cameras, receipt, rows, encoder, bins, ticks, end)
        closeup = compare_closeups(out, rows, meshes, centers, widths, hand_faces, matched, times, selection)
        target = out / 'wrist_preserving_pose.npz'
        np.savez_compressed(target, pose=tracks[selection], global0=root, betas=beta, frame_ids=frame_ids, pts=ticks)
        videos['pose'] = dict(path=str(target.relative_to(ROOT)), sha256=sha(target),
                              pose_sha256=[prior.pose_digest(p) for p in tracks[selection]])
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip())
    write(out / 'verification.json', dict(
        exit_status=0, working_head=revision, worktree_dirty=dirty, script_sha256=sha(Path(__file__)),
        source_video=receipt['video'], source_pose_sha256=[prior.pose_digest(p) for p in raw],
        previous_pose_sha256=sha(previous_track), previous_render_sha256=sha(PRIOR / 'verification.json'),
        neutral_model_sha256=sha(ROOT.parent / 'EgoSMPLX/common/utils/human_model_files/smplx/SMPLX_NEUTRAL.npz'),
        camera_pose_sha256=sha(camera_path), frames=frame_ids, pts_ticks=ticks.tolist(), duration_s=3.,
        matched=matched.tolist(), selected=selection, candidates=summary, per_frame=evidence,
        roll_balance=roll_proof,
        description=dict(joint_order=['left_elbow', 'right_elbow', 'left_wrist', 'right_wrist'],
                         cross_section_mm_from_wrist_toward_elbow=10, narrow_ratio=.75,
                         local_short=dict(sigma_s=SIGMA, max_correction_deg=float(np.rad2deg(MAX_STEP_FROM_RAW))),
                         roll_elbow_min_fraction_of_previous_p5=.90),
        videos=videos, closeup=closeup))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--render', choices=('local_hold', 'world_hold', 'local_short', 'roll_balance'))
    args = parser.parse_args()
    args.out.resolve().relative_to(ROOT / 'outputs')
    execute(args.out.resolve(), args.render)
