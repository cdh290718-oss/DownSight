"""Train wrist flow matching on archived EgoDex fits and test on frozen RoboMoCap."""
import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

import flow
from egosmplx_pipeline import golden_d_views as view
from egosmplx_pipeline.io import read, sha, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
RUNS = RUN.parent
BACKEND = ROOT.parent / 'EgoSMPLX'
TRAIN_ARCHIVE = BACKEND / 'data/EgoFishBody_smplx_params/test'
NEUTRAL = BACKEND / 'common/utils/human_model_files/smplx/SMPLX_NEUTRAL.npz'
BASELINE = ROOT / 'outputs/robomocap_wrist_preserving_20261210'
ANCHOR_LIMIT = 45.
CORRECTION_LIMIT = 45.
EDGE_BLEND = 4
WIDTH_TOLERANCE_MM = .15
WIDTH_FRACTION = .75


def load_previous():
    import importlib.util

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    prior = load('arm_temporal', RUNS / '2026-12-10_robomocap_arm_temporal/experiment.py')
    wrist = load('wrist_audit', RUNS / '2026-12-10_robomocap_22_wrist_orientation/compare.py')
    encoder = load('clip_encoder', RUNS / '2026-12-02_video003_v8h_temporal/encode.py')
    return prior, wrist, encoder


def rest_skeleton():
    with np.load(NEUTRAL, allow_pickle=False) as model:
        rest = (model['J_regressor'] @ model['v_template'])[:22]
        parents = model['kintree_table'][0, :22].astype(int)
    assert parents[20:22].tolist() == [18, 19]
    return rest, parents


def training_windows(rest, parents):
    rng = np.random.default_rng(flow.SEED)
    cohorts = {'train': ([], []), 'validation': ([], [])}
    sources = []
    for path in sorted(TRAIN_ARCHIVE.glob('*/*/final_smplx_sequence.npz')):
        key = path.relative_to(TRAIN_ARCHIVE)
        # Assign entire task categories to validation by stable hash.
        valid = int(hashlib.sha256(key.parts[0].encode()).hexdigest()[:8], 16) % 7 == 0
        group = 'validation' if valid else 'train'
        with np.load(path, allow_pickle=False) as data:
            body, frames = data['body_pose'], data['frame_indices']
            assert bool(data['body_pose_is_effective']) and bool(data['wrist_delta_must_not_be_reapplied'])
        if len(frames) < flow.WINDOW or not np.isfinite(body).all():
            continue
        candidates = np.flatnonzero(np.r_[np.convolve(np.diff(frames) == 1,
                    np.ones(flow.WINDOW - 1, dtype=int), mode='valid')] == flow.WINDOW - 1)
        if not len(candidates):
            continue
        gaze, directions = flow.arm_motion(flow.matrices(body.reshape(-1, 21, 3)), parents, rest)
        inputs, poses = cohorts[group]
        count = 2 if valid else 4
        for i, start in enumerate(rng.choice(candidates, count)):
            features, values = flow.take_window(gaze, directions, int(start), i % 2, rng)
            inputs.append(features)
            poses.append(values)
        sources.append(dict(episode=str(key.parent), sha256=sha(path), split=group, frames=len(body), windows=count))
    assert sources and all(cohorts[split][0] for split in cohorts)
    assert not ({x['episode'].split('/')[0] for x in sources if x['split'] == 'train'} &
                {x['episode'].split('/')[0] for x in sources if x['split'] == 'validation'})
    values = [np.stack(v) for group in ('train', 'validation') for v in cohorts[group]]
    return *values, sources


def anchor_envelope(anchors):
    frame = np.arange(len(anchors))
    distance = np.min(np.abs(frame[:, None] - frame[anchors][None, :]), axis=1)
    u = np.minimum(distance / EDGE_BLEND, 1.)
    return u**2 * (3. - 2. * u)


def candidates(pose, raw, root, matched, rest, parents, model, device, wrist):
    local = flow.matrices(pose[:, :21])
    palm, directions = flow.arm_motion(local, parents, rest)
    wrist_delta = wrist.angle(local[:, 19:21], flow.matrices(raw[:, 19:21]))
    # Comparing against the raw world pose is independent of the previously
    # redistributed forearm roll. Both inputs have the same camera transform.
    raw_palm = wrist.rotations(raw, root, parents)[:, 20:22]
    inherited = wrist.rotations(pose, root, parents)[:, 20:22]
    gap = wrist.angle(inherited, raw_palm)
    anchors = matched & (gap <= ANCHOR_LIMIT)
    references, features = zip(*[flow.condition(palm[:, side], anchors[:, side],
                                               directions[:, side], side) for side in range(2)])
    corrections = flow.sample(model, np.stack(features), device).transpose(1, 0, 2)
    reference = np.stack(references, axis=1)
    envelope = np.column_stack([anchor_envelope(a) for a in anchors.T])
    output = {}
    for name, target in [('interpolation', reference), ('flow', reference @ flow.matrices(corrections))]:
        offset = flow.vectors(palm.swapaxes(-1, -2) @ target)
        bound = np.minimum(1., np.deg2rad(CORRECTION_LIMIT) / np.maximum(np.linalg.norm(offset, axis=-1), 1e-9))
        output[name] = offset * bound[..., None] * envelope[..., None]
    return output, anchors, gap, wrist_delta


def guard_pose(pose, offset, packs, layer, forearms, measure, mesh, baseline_widths, floors):
    """Keep the accepted wrist section above its per-frame minimum."""
    output, gains = pose.copy(), np.zeros(offset.shape[:2])
    mesh_list, j_list, widths = [], [], []
    for i, (p, pack) in enumerate(zip(pose, packs)):
        matrices = flow.matrices(p[19:21])
        result = p.copy()
        for side in range(2):
            if not np.any(offset[i, side]):
                continue
            original = result[19 + side].copy()
            for gain in (1., .5, .25):
                result[19 + side] = flow.vectors(matrices[side] @ flow.matrices(gain * offset[i, side]))
                v, j = mesh(layer, result, pack)
                if measure(v, j, forearms)[side] >= floors[i, side]:
                    gains[i, side] = gain
                    break
            else:
                result[19 + side] = original
        v, j = mesh(layer, result, pack)
        current = np.asarray(measure(v, j, forearms))
        if np.any(current < floors[i]):
            result = p.copy()
            v, j = mesh(layer, result, pack)
            current = baseline_widths[i]
            gains[i] = 0.
        output[i] = result
        mesh_list.append(v)
        j_list.append(j)
        widths.append(current)
    return output, np.stack(mesh_list), np.stack(j_list), np.stack(widths), gains


def render(out, vertices, faces, cameras, receipt, rows, encoder, ticks, end):
    basis, origin, scale = (np.asarray(receipt['basis']), np.asarray(receipt['origin']),
                            receipt['display_scale_px_per_m'])
    frames = out / 'frames'
    compares = out / 'comparison'
    frames.mkdir()
    compares.mkdir()
    video_frames, comparison_frames = [], []
    for v, c, row in zip(vertices, cameras, rows):
        world = (v @ c[:3, :3].T + c[:3, 3]) @ basis - origin
        panels = []
        for name, direction in (('Front', np.eye(3)), ('Side', view.SIDE)):
            img = view.panel(world @ direction, faces, scale)
            bar = np.full((34, view.W, 3), 42, np.uint8)
            cv2.putText(bar, f'Wrist flow matching / {name}', (15, 23),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (246,) * 3, 1, cv2.LINE_AA)
            panels.append(np.vstack((bar, img)))
        result = np.hstack(panels)
        key = f"{row['pair']}.jpg"
        previous = cv2.imread(str(BASELINE / 'frames' / key))
        assert previous is not None and previous.shape == result.shape
        previous[:34] = 42
        for j, name in enumerate(('Front', 'Side')):
            cv2.putText(previous, f'Twist balance / {name}', (view.W * j + 15, 23),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (246,) * 3, 1, cv2.LINE_AA)
        ff, cf = frames / key, compares / key
        for file, image in ((ff, result), (cf, np.vstack((previous, result)))):
            assert cv2.imwrite(str(file), image, [cv2.IMWRITE_JPEG_QUALITY, 94])
        video_frames.append(ff)
        comparison_frames.append(cf)
    bins = Path(read(ROOT / 'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    encoder.OUT = out
    return {name: encoder.encode(bins, f'robomocap_wrist_flow_{name}', images, ticks, end)
            for name, images in [('pose', video_frames), ('comparison', comparison_frames)]}


def assess(out, model, device, rest, parents, train_info):
    sys.path.insert(0, str(RUNS / '2026-12-09_robomocap_silhouette_diagnosis'))
    import audit_robo as audit

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    prior, wrist, encoder = load_previous()
    receipt = read(prior.SOURCE / 'render_verification.json')
    assert sha(prior.SOURCE_VIDEO) == receipt['video']['sha256']
    window = read(prior.SOURCE / 'window.json')
    rows = window['pairs']
    scores = read(prior.SOURCE / 'comparison.json')['rows']
    raw, root, beta, matched = prior.read_track(rows, receipt['frames'], scores)
    baseline_receipt = read(BASELINE / 'verification.json')
    baseline_path = BASELINE / 'wrist_preserving_pose.npz'
    assert baseline_receipt['selected'] == 'roll_balance' and baseline_receipt['source_video'] == receipt['video']
    assert sha(baseline_path) == baseline_receipt['videos']['pose']['sha256']
    with np.load(baseline_path, allow_pickle=False) as bundle:
        pose, ticks, ids = bundle['pose'], bundle['pts'], bundle['frame_ids']
        assert ids.tolist() == [r['left_frame'] for r in rows]
        assert np.array_equal(bundle['global0'], root) and np.array_equal(bundle['betas'], beta)
    assert np.array_equal(np.rint((np.array([r['t_s'] for r in rows]) - rows[0]['t_s']) * 60000), ticks)
    offsets, anchors, gap, local_gap = candidates(pose, raw, root, matched, rest, parents, model, device, wrist)

    camera_path = audit.WORK / window['session'] / 'cameras/poses.npz'
    assert sha(camera_path) == receipt['inputs']['camera_pose_sha256']
    with np.load(camera_path, allow_pickle=False) as data:
        cameras = data['T_world_left_eye'][ids].astype(float)
    model_smplx, _ = audit.src.v3.ref.common.setup_model()
    layer = model_smplx.layer['neutral'].eval()
    faces = np.asarray(layer.faces, np.int32)
    weights = layer.lbs_weights.numpy()
    forearms = [faces[weights[faces][:, :, [18+i, 20+i]].sum(axis=2).mean(axis=1) >= .65] for i in range(2)]
    packs = [dict(global0=g, betas=b) for g, b in zip(root, beta)]
    measurements = baseline_receipt['per_frame']['roll_balance']
    baseline_widths = np.asarray(measurements['wrist_width_mm'])
    neutral_width = np.asarray(measurements['zero_rotation_wrist_width_mm'])
    # The archived counterfactual zero-wrist dimensions came from the pre-roll
    # pose. Recompute the reference after roll allocation for a common denominator.
    zero_pose = pose.copy()
    zero_pose[:, 19:21] = 0.
    zero_widths = np.asarray([audit.wrist_width(*audit.src.mesh(layer, p, pack), forearms)
                              for p, pack in zip(zero_pose, packs)])
    assert neutral_width.shape == zero_widths.shape == baseline_widths.shape
    floors = np.minimum(baseline_widths, WIDTH_FRACTION * zero_widths) - WIDTH_TOLERANCE_MM
    baseline_j = np.stack([audit.src.mesh(layer, p, pack)[1][:22] for p, pack in zip(pose, packs)])
    conditioned = {}
    for tag, offset in offsets.items():
        p, mesh, joints, widths, gains = guard_pose(
            pose, offset, packs, layer, forearms, audit.wrist_width, audit.src.mesh, baseline_widths, floors)
        np.testing.assert_allclose(joints[:, :22], baseline_j, atol=1e-6)
        assert np.array_equal(p[:, 19:21][anchors], pose[:, 19:21][anchors])
        assert np.array_equal(p[:, :19], pose[:, :19]) and np.array_equal(p[:, 21:], pose[:, 21:])
        conditioned[tag] = p, mesh, widths, gains
    print('Wrist correction generated and checked before opening the held-out reference.', flush=True)

    # The official motion is opened after all fitted candidates have been fixed.
    reference_path = wrist.OFFICIAL
    previous_audit = read(RUNS / '2026-12-10_robomocap_22_wrist_orientation/evidence/verification.json')
    assert sha(reference_path) == previous_audit['official_motion_sha256']
    ref_ids = [r['reference_index'] for r in scores]
    with np.load(reference_path, allow_pickle=False) as official:
        targets = official['T_world_wrist'][ref_ids, :, :3, :3]
        direct = official['hand_state_names'][official['hand_state'][ref_ids]] == 'ace_sample'
    lift = cameras[:, None, :3, :3]
    inherited = (lift @ wrist.rotations(pose, root, parents))[:, 20:22]
    evidence, summary = {}, {}
    for tag, pack in [('twist_balance', (pose, None, baseline_widths, np.zeros_like(gap))),
                      *conditioned.items()]:
        p, _, widths, gains = pack
        orientation = (lift @ wrist.rotations(p, root, parents))[:, 20:22]
        error = wrist.angle(orientation, targets)
        step = wrist.angle(orientation[:-1], orientation[1:])
        update = wrist.angle(orientation, inherited)
        groups = {'all': np.ones_like(anchors), 'wilor_missing': ~matched,
                  'low_confidence': ~anchors, 'direct_low_confidence': direct & ~anchors}
        cohorts = {}
        for name, mask in groups.items():
            cohorts[name] = [dict(count=int(selected.sum()),
                                  mean_deg=float(vals[selected].mean()) if selected.any() else None,
                                  median_deg=float(np.median(vals[selected])) if selected.any() else None)
                             for vals, selected in zip(error.T, mask.T)]
        summary[tag] = dict(official_wrist_error=cohorts, step_p95_deg=np.percentile(step, 95, axis=0).tolist(),
                            width_p05_mm=np.percentile(widths, 5, axis=0).tolist(),
                            narrowed_frames=(widths < WIDTH_FRACTION * zero_widths).sum(axis=0).tolist(),
                            changed_frames=(gains > 0.).sum(axis=0).tolist(),
                            max_wrist_update_deg=update.max(axis=0).tolist())
        evidence[tag] = dict(error_deg=error.tolist(), step_deg=step.tolist(), width_mm=widths.tolist(),
                             gains=gains.tolist(), update_deg=update.tolist())
        print(tag, summary[tag], flush=True)

    flow_pose, mesh, _, _ = conditioned['flow']
    videos = render(out, mesh, faces, cameras, receipt, rows, encoder, ticks,
                    receipt['video']['stream']['duration_ts'])
    track = out / 'wrist_flow_pose.npz'
    np.savez_compressed(track, pose=flow_pose, global0=root, betas=beta, frame_ids=ids, pts=ticks)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip())
    write(out / 'verification.json', dict(
        exit_status=0, working_head=revision, worktree_dirty=dirty,
        script_sha256=sha(Path(__file__)), flow_source_sha256=sha(RUN / 'flow.py'),
        model_sha256=sha(NEUTRAL), camera_pose_sha256=sha(camera_path), previous_pose_sha256=sha(baseline_path),
        official_wrist_sha256=sha(reference_path), raw_video=receipt['video'],
        frames=ids.tolist(), ticks=ticks.tolist(), matched=matched.tolist(), anchors=anchors.tolist(),
        official_direct=direct.tolist(), anchor_disagreement_deg=gap.tolist(),
        local_wrist_delta_vs_raw_deg=local_gap.tolist(), guard_floor_mm=floors.tolist(),
        zero_width_mm=zero_widths.tolist(), settings=dict(anchor_threshold_deg=ANCHOR_LIMIT,
             update_cap_deg=CORRECTION_LIMIT, blend_frames=EDGE_BLEND,
             wrist_width_tolerance_mm=WIDTH_TOLERANCE_MM, wrist_section_ratio=WIDTH_FRACTION),
        locked_center_checked=True, locked_anchors_checked=True, unchanged_hand_fingers_checked=True,
        summary=summary, per_frame=evidence, videos=videos,
        pose=dict(path=str(track.relative_to(ROOT)), sha256=sha(track)), train=train_info))


def main(out, device):
    torch.set_num_threads(4)
    rest, parents = rest_skeleton()
    x, y, u, v, sources = training_windows(rest, parents)
    print(f'Prepared {len(x)} training and {len(u)} validation windows from {len(sources)} episodes.', flush=True)
    model, history, validation = flow.train(x, y, u, v, device)
    checkpoint = out / 'wrist_flow.pt'
    torch.save(model.state_dict(), checkpoint)
    info = dict(device=device, checkpoint_path=str(checkpoint.relative_to(ROOT)), checkpoint_sha256=sha(checkpoint),
                train_windows=len(x), validation_windows=len(u), sources=sources, history=history,
                validation=validation, config=dict(window=flow.WINDOW, width=flow.WIDTH, seed=flow.SEED,
                  sigma=flow.SIGMA, steps=flow.STEPS, sample_seeds=flow.SAMPLE_SEEDS, batch_size=flow.BATCH,
                  epochs=flow.EPOCHS, learning_rate=flow.LEARNING_RATE))
    write(out / 'training.json', info)
    assess(out, model, device, rest, parents, info)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    args.out.relative_to(ROOT / 'outputs')
    main(args.out, args.device)
