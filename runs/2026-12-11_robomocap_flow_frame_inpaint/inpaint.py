"""Reconstruct only selected gaps in the frozen v7 RoboMoCap clip."""
import importlib.util
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import smplx
import torch
import torch.nn.functional as F

from egosmplx_pipeline import golden_d_views as view
from egosmplx_pipeline.io import read, sha, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT / 'outputs/robomocap_flow_frame_inpaint_continuity_20261211'
PREV = ROOT / 'outputs/robomocap_v7_official22_20261210'
STEREO = ROOT / 'outputs/robomocap_stereo_fullbody_flow_20261211'
SURFACE = ROOT / 'outputs/robomocap_v7_fullbody_refine_geometry_20261211/verification.json'
ARMS = (13, 14, 16, 17, 18, 19)


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select_gaps(hits, n):
    """Choose two separated interior peaks and the final two shoulder frames."""
    centers = []
    for index in np.argsort(-hits, kind='stable'):
        if 5 <= index < n - 14 and all(abs(index - j) >= 18 for j in centers):
            centers.append(int(index))
            if len(centers) == 2:
                break
    assert len(centers) == 2
    return [(i - 1, i + 3, 'fullbody') for i in sorted(centers)] + [(n - 2, n, 'shoulders_elbows')]


def interpolate(p, pelvis, t, gaps):
    rotation, position = p.copy(), pelvis.copy()
    active = np.zeros((len(rotation), 21), dtype=bool)
    n = len(rotation)
    for left, right, region in gaps:
        anchor = left - 1
        if right < n:
            interval = t[left:right]
            for j in range(20):
                q = Rotation.from_matrix(p[[anchor, right], j])
                rotation[left:right, j] = Slerp(t[[anchor, right]], q)(interval).as_matrix()
            fraction = (interval - t[anchor]) / (t[right] - t[anchor])
            position[left:right] = (1. - fraction[:, None]) * pelvis[anchor] + fraction[:, None] * pelvis[right]
            active[left:right] = True
        else:
            for j in ARMS:
                history = p[anchor - 3:anchor + 1, j]
                dq = Rotation.from_matrix(history[:-1].transpose(0, 2, 1) @ history[1:]).as_rotvec()
                rate = np.median(dq / np.diff(t[anchor - 3:anchor + 1])[:, None], axis=0)
                rate *= min(1., np.deg2rad(150) / max(np.linalg.norm(rate), 1e-8))
                rotation[left:right, j] = p[anchor, j] @ Rotation.from_rotvec(
                    (t[left:right] - t[anchor])[:, None] * rate).as_matrix()
            active[left:right, ARMS] = True
    return rotation, position, active


def solve(fit, rig, base, trans, camera_world, xy, stereo, valid, calibration, mask, proposal,
          strength, remaining):
    tensor = fit.tensor
    enabled = tensor(mask[:, :20, None])
    move = tensor(mask[:, -1, None])
    changed = torch.from_numpy(mask.any(1))
    use_xy = valid & changed[:, None, None]
    weights = torch.ones_like(valid, dtype=torch.float32)
    weights[:, :, 16:22] = 1.65
    weighted = weights[use_xy]
    rw, tw = camera_world[:, :3, :3], camera_world[:, :3, 3]
    prior_arm = tensor(proposal[:, :-1]) * .48
    prior_xyz = .48 * (rw.transpose(1, 2) @ tensor(proposal[:, -1, :, None]))[..., 0] * .20
    offset = torch.zeros((len(base), 20, 3), requires_grad=True)
    shift = torch.zeros_like(trans, requires_grad=True)
    optimizer = torch.optim.Adam([dict(params=[offset], lr=.011), dict(params=[shift], lr=.0011)])
    reference = rig.forward(base, trans)
    world = fit.transform(reference, rw, tw)
    region = changed[2:] | changed[1:-1] | changed[:-2]
    crossing_faces = rig.shoulder_faces
    seam = changed[1:] ^ changed[:-1]
    inside = changed[1:] & changed[:-1]
    motion_joints = [0, 9, 12, 13, 14, 16, 17, 18, 19]
    baseline_motion = (base[1:, motion_joints] - base[:-1, motion_joints]).norm(dim=(-2, -1))
    seam_limit = baseline_motion[seam] + .062
    inside_limit = baseline_motion[inside] + .13
    trace = []
    for i in range(121):
        r = .48 * (offset / .48).tanh() * enabled
        z = .032 * (shift / .032).tanh() * move
        fitted = torch.cat((base[:, :20] @ fit.rotations(r), base[:, 20:]), dim=1)
        j, mesh = rig.forward(fitted, trans + z, surface=True)
        pix = fit.project(j, stereo, calibration)
        error = ((pix - xy).square().sum(-1) / 25)[use_xy]
        pixel = (((1 + error).sqrt() - 1) * weighted).sum() / weighted.sum()
        pose = fit.transform(j, rw, tw)
        center = ((pose[changed] - world[changed]) / .024).square().mean()
        change = (pose[2:] - 2. * pose[1:-1] + pose[:-2])[region] / .009
        collar = fitted[changed, 13:15]
        cosine = (collar.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.) * .5
        collar_penalty = F.relu(np.cos(.36) - cosine).mean()
        shape = rig.shape_loss(mesh[changed])
        if i % 10 == 0:
            hits = fit.refresh_collisions(mesh[changed], crossing_faces, remaining)
        overlap = fit.collision_loss(mesh[changed], hits)
        prior = (((r - prior_arm) * enabled / .25).square().mean()
                 + ((z - prior_xyz) * move / .030).square().mean())
        movement = (fitted[1:, motion_joints] - fitted[:-1, motion_joints]).norm(dim=(-2, -1))
        edge_penalty = (F.relu(movement[seam] - seam_limit) / .075).square().mean()
        inside_penalty = (F.relu(movement[inside] - inside_limit) / .16).square().mean()
        loss = (pixel + .18 * center + .16 * change.square().mean()
                + .10 * ((r[1:] - r[:-1]) / .15).square().mean()
                + 1.75 * shape[:2].sum() + .6 * shape[2:].sum()
                + .32 * overlap + .35 * collar_penalty + strength * prior
                + 2.6 * edge_penalty + .50 * inside_penalty)
        if i in (0, 40, 80, 120):
            trace.append(dict(step=i, loss=float(loss.detach()), pixel=float(pixel.detach()),
                              shape=shape.detach().tolist(), overlap=float(overlap.detach()),
                              edge_penalty=float(edge_penalty.detach())))
        if i < 120:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if i in (69, 99):
                for group in optimizer.param_groups:
                    group['lr'] *= .43
    return fitted.detach().numpy(), (trans + z).detach().numpy(), trace


def view_rows(meshes, frames, repair, proof, fit):
    groups = ('interpolation', 'flow', 'comparison')
    for group in groups:
        (OUT / group).mkdir(exist_ok=True)
    videos = {g: [] for g in groups}
    basis, origin = np.array(proof['basis']), np.array(proof['origin'])
    scale = proof['scale_px_per_m']
    for i, frame in enumerate(frames):
        code = f'robo{frame:04d}.jpg'
        old = PREV / 'frames' / code
        original = cv2.imread(str(old))
        things = [original]
        for group, label in (('interpolation', 'Anchor interpolation'), ('flow', 'Flow Matching + stereo')):
            dest = OUT / group / code
            if not repair[i]:
                dest.write_bytes(old.read_bytes())
                row = original.copy()
            else:
                row_views = []
                for side, direction in (('Front', np.eye(3)), ('Side', view.SIDE)):
                    placement = (meshes[group][i] @ basis - origin) @ direction
                    pic = view.panel(placement, meshes['faces'], scale)
                    bar = np.full((34, view.W, 3), 42, np.uint8)
                    cv2.putText(bar, f'{label} | {side}', (14, 22), cv2.FONT_HERSHEY_SIMPLEX,
                                .53, (246,) * 3, 1, cv2.LINE_AA)
                    row_views.append(np.vstack((bar, pic)))
                row = np.hstack(row_views)
                assert cv2.imwrite(str(dest), row, [cv2.IMWRITE_JPEG_QUALITY, 94])
            videos[group].append(dest)
            if not repair[i]:
                row[:34] = 42
                cv2.putText(row, f'{label} | anchor unchanged', (14, 22), cv2.FONT_HERSHEY_SIMPLEX,
                            .53, (246,) * 3, 1, cv2.LINE_AA)
            things.append(row)
        path = OUT / 'comparison' / code
        assert cv2.imwrite(str(path), np.vstack(things), [cv2.IMWRITE_JPEG_QUALITY, 93])
        videos['comparison'].append(path)
    encoder = fit.load('gap_encoder', 'runs/2026-12-02_video003_v8h_temporal/encode.py')
    encoder.OUT = OUT
    ff = Path(read(ROOT / 'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    return {name: encoder.encode(ff, f'robomocap_flow_inpaint_{name}', files,
                                  np.array(proof['timing_ticks']), proof['video']['stream']['duration_ts'])
            for name, files in videos.items()}


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    sys.path.insert(0, str(ROOT / 'runs/2026-12-11_robomocap_stereo_fullbody_flow'))
    stereo_clip = load('stereo_clip', 'runs/2026-12-11_robomocap_stereo_fullbody_flow/clip.py')
    prior = stereo_clip.prior
    past = load('body_clip', 'runs/2026-12-11_robomocap_fullbody_flow/clip.py')
    fit = load('body_geometry', 'runs/2026-12-11_robomocap_v7_fullbody_refine/refine.py')
    renderer = fit.load('v7_renderer', 'runs/2026-12-10_robomocap_v7_official22_video/render.py')
    source = renderer.SOURCE
    proof = read(PREV / 'verification.json')
    assert sha(ROOT / proof['video']['path']) == proof['video']['sha256']
    shape_receipt = read(SURFACE)
    assert shape_receipt['original']['sha256'] == proof['video']['sha256']
    raw_surface = shape_receipt['metrics']['v7']['surface'][:2]
    raw_hits = np.array([s['crossing_pairs'] for s in raw_surface]).sum(0)
    window = read(source / 'window.json')
    frames, keys = ([r[k] for r in window['pairs']] for k in ('left_frame', 'pair'))
    assert frames == proof['frame_ids'] == shape_receipt['frames']
    t = np.array(proof['timing_ticks']) / 60000.
    body, root, delta, translation, beta, *_ = renderer.body_track(keys, read(source / 'projection_summary.json'))
    camera_path = source / window['session'] / 'cameras/poses.npz'
    assert sha(camera_path) == proof['camera_sha256']
    with np.load(camera_path, allow_pickle=False) as data:
        camera_world = data['T_world_left_eye'][frames].astype(float)
    rw, tw = camera_world[:, :3, :3], camera_world[:, :3, 3]
    rest, parents = stereo_clip.load_rest()
    layer = smplx.SMPLX(str(stereo_clip.WEIGHTS), gender='neutral', num_betas=10, use_pca=False,
                        flat_hand_mean=False).eval()
    rig = fit.Body(layer)
    v7 = np.concatenate(((prior.matrix(delta) @ prior.matrix(root))[:, None], prior.matrix(body)), axis=1)
    caps = v7[:, :20].copy()
    caps[:, 0] = rw @ caps[:, 0]
    pelvis = (rw @ (rest[0] + translation)[..., None])[..., 0] + tw
    gaps = select_gaps(raw_hits, len(frames))
    seed, estimate, active = interpolate(caps, pelvis, t, gaps)
    # Changes to values in the masked region must have no effect on the seed.
    redacted_rot, redacted_trans = caps.copy(), pelvis.copy()
    redacted_rot[active[:, :20]] = np.nan
    redacted_trans[active[:, -1]] = np.nan
    replay, replay_t, replay_mask = interpolate(redacted_rot, redacted_trans, t, gaps)
    assert np.array_equal(seed, replay) and np.array_equal(estimate, replay_t) and np.array_equal(active, replay_mask)
    deleted = active.any(1)
    recover = v7.copy()
    recover[:, :20] = seed
    recover[:, 0] = rw.transpose(0, 2, 1) @ recover[:, 0]
    trans_estimate = (rw.transpose(0, 2, 1) @ (estimate - tw)[..., None])[..., 0] - rest[0]
    recover[:, :20][~active[:, :20]] = v7[:, :20][~active[:, :20]]
    trans_estimate[~active[:, -1]] = translation[~active[:, -1]]
    xy, cameras, valid, calibration = fit.observations(source, keys)
    stereo = cameras.numpy()
    intr = [[c['official_opencv_fisheye_K'][0][0], c['official_opencv_fisheye_K'][1][1],
             c['official_opencv_fisheye_K'][0][2], c['official_opencv_fisheye_K'][1][2]] for c in calibration]
    dist = [np.array(c['official_opencv_fisheye_D']).ravel() for c in calibration]
    cam_rot = rw[:, None] @ stereo[..., :3, :3].transpose(0, 1, 3, 2)
    cam_center = tw[:, None] - (cam_rot @ stereo[..., :3, 3, None])[..., 0]
    tri, dual = past.triangulate(xy.numpy(), valid.numpy(), stereo, calibration)
    tri_world = tri @ rw.transpose(0, 2, 1) + tw[:, None]
    links = np.linalg.norm(tri[:, 1:] - tri[:, parents[1:]], axis=-1)
    usable = dual[:, 1:] & dual[:, parents[1:]] & (links > .06)
    ratio = float(np.clip(np.median((np.linalg.norm(rest[1:] - rest[parents[1:]], axis=-1)
                                      / np.maximum(links, .01))[usable]), .80, 1.25))
    origin = np.where(dual[:, :1], tri_world[:, 0], estimate)
    observed = (tri_world - origin[:, None]) * ratio + origin[:, None]
    model = stereo_clip.StereoVelocity()
    weights = STEREO / 'stereo_reprojection.pt'
    assert sha(weights) == read(STEREO / 'training.json')['trained']['stereo_reprojection']['weight_sha256']
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True)['state_dict'])
    proposal = stereo_clip.infer(model, seed, estimate, observed, dual, active, xy.numpy(), valid.numpy(),
                                 cam_rot, cam_center, intr, dist, True)
    assert np.array_equal(proposal[~active], np.zeros_like(proposal[~active]))
    intersections = load('mesh_intersections',
        'runs/2026-12-03_v9h_v9_dv3_rw100/intersections.py').intersections
    tracks = {'original': (v7, translation), 'interpolation': (recover, trans_estimate)}
    traces = {}
    for name, strength in (('interpolation_stereo', 0.), ('flow', .85)):
        p, d, trace = solve(fit, rig, fit.tensor(recover), fit.tensor(trans_estimate),
                            fit.tensor(camera_world), xy, cameras, valid, calibration,
                            active, proposal, strength, intersections)
        p = p.astype(float)
        full_mask = np.pad(active[:, :20], ((0, 0), (0, 2)))
        p[~full_mask] = v7[~full_mask]
        d[~active[:, -1]] = translation[~active[:, -1]]
        tracks[name] = (p, d)
        traces[name] = trace
    scores, meshes = {}, {'faces': rig.faces}
    for label, (p, d) in tracks.items():
        assert np.array_equal(p[~deleted], v7[~deleted]) and np.array_equal(d[~deleted], translation[~deleted])
        assert np.array_equal(p[:, 20:], v7[:, 20:])
        axes = prior.vector(p).astype(np.float32)
        subset = rig.forward(fit.tensor(p), fit.tensor(d))
        data = (fit.project(subset, cameras, calibration) - xy).square().sum(-1).numpy()
        verts = renderer.mesh(layer, axes[:, 1:], axes[:, 0], np.zeros_like(delta), d, beta)
        metrics = rig.patch_metrics(verts[deleted], intersections)
        counts = np.array([m['crossing_pairs'] for m in metrics[:2]])
        scores[label] = dict(removed_rmse_px=float(np.sqrt(data[valid.numpy() & deleted[:, None, None]].mean())),
                             last_rmse_px=float(np.sqrt(data[-1][valid.numpy()[-1]].mean())),
                             shoulder_crossings_removed=counts.tolist(),
                             last_shoulder_crossings=counts[:, -1].tolist(),
                             last_shoulder_fold_p95=[m['fold_p95_deg'][-1] for m in metrics[:2]])
        meshes[label] = verts @ rw.transpose(0, 2, 1) + tw[:, None]
        print(label, scores[label], flush=True)
    track = OUT / 'inpainted_poses.npz'
    np.savez_compressed(track, frames=frames, replace=active,
                        **{k + '_rotations': x[0] for k, x in tracks.items()},
                        **{k + '_translation': x[1] for k, x in tracks.items()})
    # Compare the final candidates with the official rotations only after fitting.
    with np.load(past.REFERENCE, allow_pickle=False) as data:
        ids = [r['reference_index'] for r in read(source / 'comparison.json')['rows']]
        official = np.concatenate((prior.matrix(data['global_orient'][ids])[:, None],
                                   prior.matrix(data['body_pose'][ids, :19])), axis=1)
    for name, (pose, _) in tracks.items():
        camera = pose[:, :20].copy()
        camera[:, 0] = rw @ camera[:, 0]
        err = np.rad2deg(np.linalg.norm(prior.vector(camera.swapaxes(-1, -2) @ official), axis=-1))
        scores[name].update(removed_rotation_error_deg=float(err[active[:, :20]].mean()),
                            last_arm_rotation_error_deg=float(err[-1, ARMS].mean()))
    result = dict(exit_status=0, source=proof['video'], model_sha256=sha(weights), twists_sha256=sha(track),
                  camera_sha256=sha(camera_path), shoulder_diagnostics_sha256=sha(SURFACE), frames=frames,
                  intervals=[dict(frames=frames[a:b], clip_s=t[a:b].tolist(), channels=kind,
                                  prior_frame=frames[a-1], next_frame=frames[b] if b < len(frames) else None)
                             for a, b, kind in gaps],
                  preserved_frames=int((~deleted).sum()), erased_pose_window_independence=True,
                  traces=traces, scores=scores)
    print('Rendering completed gap proposals onto the original clip timeline.', flush=True)
    result['videos'] = view_rows(meshes, frames, deleted, proof, fit)
    write(OUT / 'verification.json', result)


if __name__ == '__main__':
    main()
