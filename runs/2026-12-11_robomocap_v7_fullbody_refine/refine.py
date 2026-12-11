"""Jointly refine v7's body track against stereo and shoulder/elbow surface terms."""
import importlib.util
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import smplx
from smplx.lbs import batch_rodrigues
import torch
import torch.nn.functional as F

from egosmplx_pipeline import golden_d_views as view
from egosmplx_pipeline.io import read, sha, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT / 'outputs/robomocap_v7_fullbody_refine_geometry_20261211'
PREV = ROOT / 'outputs/robomocap_v7_official22_20261210'
ARM = (16, 17, 18, 19)
NAMES = ('left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow')
STEPS = 210


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def rotations(x):
    return batch_rodrigues(x.reshape(-1, 3)).reshape(*x.shape[:-1], 3, 3)


def transform(x, rotation, translation):
    return x @ rotation.transpose(-1, -2) + translation[:, None]


def observations(source, keys):
    inputs = {}
    for file in sorted((source / 'body').glob('*/prepared.json')):
        inputs.update({r['pair']: r for r in read(file)['items']})
    rows = [inputs[k] for k in keys]
    xy = np.array([[p['xy'] for p in sorted(row['points'], key=lambda p: p['native_index'])]
                   for row in rows]).transpose(0, 2, 1, 3)
    calibrations = [read(source / f'camera_{side}.json') for side in ('left', 'right')]
    stereo = tensor([[row['inputs']['views'][side]['camera']['left_to_view'] for side in ('left', 'right')]
                     for row in rows])
    sizes = np.array([c['official_opencv_fisheye_size'] for c in calibrations])
    visible = ((xy >= 0) & (xy < sizes[None, :, None])).all(axis=3)
    visible[:, :, 15] = False
    return tensor(xy), stereo, torch.from_numpy(visible), calibrations


def project(joints, stereo, calibration):
    all_pixels = []
    for eye, settings in enumerate(calibration):
        points = transform(joints, stereo[:, eye, :3, :3], stereo[:, eye, :3, 3])
        x = points[..., :2]
        r = torch.linalg.vector_norm(x, dim=-1).clamp_min(1e-7)
        theta = torch.atan2(r, points[..., 2])
        d = tensor(settings['official_opencv_fisheye_D']).flatten()
        powers = theta.square()
        radius = theta * (1 + powers * (d[0] + powers * (d[1] + powers * (d[2] + powers * d[3]))))
        k = tensor(settings['official_opencv_fisheye_K'])
        all_pixels.append((x * (radius / r)[..., None]) @ k[:2, :2].T + k[:2, 2])
    return torch.stack(all_pixels, dim=1)


class Body:
    def __init__(self, layer):
        self.parents = layer.parents.tolist()
        self.rest = layer.J_regressor @ layer.v_template
        self.template = layer.v_template
        self.faces = np.asarray(layer.faces, dtype=np.int32)
        self.weights = layer.lbs_weights
        self.hand_and_face = rotations(layer.pose_mean[66:].reshape(33, 3))
        self.offset = self.rest[1:] - self.rest[self.parents[1:]]
        self.nominal = torch.eye(3)
        self.patches = []
        rim = {}
        rng = np.random.default_rng(112)
        for joint, radius in zip(ARM, (.122, .122, .077, .077)):
            dist = np.linalg.norm(self.template.numpy() - self.rest[joint].numpy(), axis=1)
            faces = self.faces[(dist[self.faces] < radius).all(axis=1)]
            full_edges = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
            edge, owner, counts = np.unique(full_edges, axis=0, return_inverse=True, return_counts=True)
            seq = np.argsort(owner, kind='stable')[np.repeat(counts == 2, counts)].reshape(-1, 2)
            ids = rng.choice(len(seq), size=min(len(seq), 150), replace=False)
            rim[joint] = (faces, edge[counts == 2][ids], faces[(seq[ids] % len(faces))])
        vertices = np.unique(np.concatenate([faces.ravel() for faces, _, _ in rim.values()]))
        for faces, edges, neighbors in rim.values():
            self.patches.append((faces, np.searchsorted(vertices, edges), np.searchsorted(vertices, neighbors)))
        self.local_template = self.template[vertices]
        self.local_weights = self.weights[vertices]
        self.local_dirs = layer.posedirs.reshape(-1, len(self.template), 3)[:, vertices].reshape(486, -1).contiguous()
        self.vertices = vertices
        self.shoulder_faces = [np.searchsorted(vertices, item[0]).astype(np.int32) for item in self.patches[:2]]
        self.reference = self.surface(self.local_template[None])

    def forward(self, local, translation, surface=False):
        local = torch.cat((local, self.hand_and_face[None].expand(len(local), -1, -1, -1)), dim=1)
        world, points = [local[:, 0]], [self.rest[0] + translation]
        n = 55 if surface else 22
        for i, parent in enumerate(self.parents[1:n], 1):
            world.append(world[parent] @ local[:, i])
            points.append(points[parent] + (world[parent] @ self.offset[i - 1, :, None])[..., 0])
        joints = torch.stack(points, dim=1)
        if not surface:
            return joints
        rotation = torch.stack(world, dim=1)
        correction = (local[:, 1:] - self.nominal).reshape(len(local), -1) @ self.local_dirs
        corrected = self.local_template + correction.reshape(len(local), -1, 3)
        translation = joints - (rotation @ self.rest[..., None])[..., 0]
        blend = (self.local_weights @ rotation.reshape(len(local), 55, 9)).reshape(len(local), -1, 3, 3)
        mesh = (blend @ corrected[..., None])[..., 0] + self.local_weights @ translation
        return joints[:, :22], mesh

    def surface(self, vertices):
        lengths, cosines = [], []
        for _, edges, adjacent in self.patches:
            a, b = vertices[:, edges].unbind(2)
            lengths.append(torch.linalg.vector_norm(a - b, dim=-1))
            tris = vertices[:, adjacent]
            normals = F.normalize(torch.cross(tris[..., 1, :] - tris[..., 0, :],
                                              tris[..., 2, :] - tris[..., 0, :], dim=-1), dim=-1)
            cosines.append((normals[:, :, 0] * normals[:, :, 1]).sum(-1))
        return lengths, cosines

    def shape_loss(self, vertices):
        lengths, cosines = self.surface(vertices)
        result = []
        for length, cosine, nominal, normal in zip(lengths, cosines, *self.reference):
            ratio = length / nominal.clamp_min(.0001)
            minimum = torch.cos((normal.clamp(-1, 1).acos() + .35).clamp(min=.80, max=2.5))
            stretch = (F.relu(.74 - ratio).square() + .5 * F.relu(ratio - 1.35).square()).mean()
            bend = F.relu(minimum - cosine).square().mean()
            result.append(4 * stretch + 1.5 * bend)
        return torch.stack(result)

    def patch_metrics(self, vertices, count_collisions):
        lengths, cosines = self.surface(tensor(vertices[:, self.vertices]))
        result = []
        for i, ((faces, _, _), length, cosine, nominal) in enumerate(
                zip(self.patches, lengths, cosines, self.reference[0])):
            ratio = (length / nominal.clamp_min(.0001)).numpy()
            fold = torch.rad2deg(cosine.clamp(-1, 1).acos()).numpy()
            hits = [len(count_collisions(v, faces)) for v in vertices]
            result.append(dict(patch=NAMES[i], crossing_pairs=hits, fold_p95_deg=np.percentile(fold, 95, axis=1).tolist(),
                               sharp_over_60_deg=(fold > 60).sum(1).tolist(),
                               length_ratio_p05=np.percentile(ratio, 5, axis=1).tolist()))
        return result


def refresh_collisions(mesh, faces_by_side, intersections):
    frames, triangles = [], []
    for i, vertices in enumerate(mesh.detach().numpy()):
        for faces in faces_by_side:
            hits = intersections(vertices, faces)
            frames.extend([i] * len(hits))
            triangles.extend(faces[hits].tolist())
    return (torch.tensor(frames, dtype=torch.long),
            torch.tensor(triangles, dtype=torch.long).reshape(-1, 2, 3))


def collision_loss(mesh, hits):
    ids, triangles = hits
    if not len(ids):
        return mesh.sum() * 0.
    a, b = mesh[ids[:, None, None], triangles].unbind(1)

    def straddle(points, plane):
        normal = F.normalize(torch.cross(plane[:, 1] - plane[:, 0], plane[:, 2] - plane[:, 0], dim=-1), dim=-1)
        distances = ((points - plane[:, :1]) * normal[:, None]).sum(-1)
        return torch.minimum(distances.max(-1).values, -distances.min(-1).values)

    depth = torch.minimum(straddle(a, b), straddle(b, a))
    return (depth / .002).relu().square().sum() / (len(mesh) * 22)


def refine(rig, base, translation, xy, stereo, visible, calibration, cam_to_world, intersections):
    start_j, _ = rig.forward(base, translation, surface=True)
    start_world = transform(start_j, cam_to_world[:, :3, :3], cam_to_world[:, :3, 3])
    step = torch.zeros((len(base), 22, 3), requires_grad=True)
    shift = torch.zeros_like(translation, requires_grad=True)
    train = torch.ones((1, 22, 1))
    train[:, 20:22] = 0.
    cap = tensor([11., 10., 10., 12., 13., 13., 12., 12., 12., 12., 10., 10., 9., 32., 32., 8.,
                  58., 58., 70., 70., 0., 0.]).reshape(1, 22, 1) * (np.pi / 180)
    weight = torch.ones_like(visible, dtype=torch.float32)
    weight[:, :, 16:20] = 2.7
    weight[:, :, [0, 4, 5, 7, 8, 10, 11, 20, 21]] = 1.55
    shoulder_valid = visible[:, :, 16:18]
    shoulder_before = ((project(start_j, stereo, calibration) - xy).square().sum(-1)[:, :, 16:18]
                       [shoulder_valid].mean().sqrt())
    elbow_axes = load('elbow_axes', 'runs/2026-11-24_elbow_limits/limits.py')
    elbow = [elbow_axes.Elbow(rig.rest.numpy(), i) for i in range(2)]
    basis = tensor(np.stack([e.axes for e in elbow]))
    optim = torch.optim.Adam([dict(params=[step], lr=.015), dict(params=[shift], lr=.0014)])
    trace = []
    for iteration in range(STEPS + 1):
        angular = cap * (step / cap.clamp_min(.01)).tanh() * train
        local = rotations(angular) @ base
        j, mesh = rig.forward(local, translation + shift, surface=True)
        error = project(j, stereo, calibration) - xy
        pixel = ((1 + (error.square().sum(-1) / 16)).sqrt() - 1)[visible]
        data = (pixel * weight[visible]).sum() / weight[visible].sum()
        placed = transform(j, cam_to_world[:, :3, :3], cam_to_world[:, :3, 3])
        retain = ((placed - start_world) / .018).square().mean()
        accel = (placed[2:] - 2. * placed[1:-1] + placed[:-2]) / .006
        time = accel.square().mean() + .4 * ((angular[1:] - angular[:-1]) / .10).square().mean()
        collar = local[:, 13:15]
        cosine = (collar.diagonal(dim1=-1, dim2=-2).sum(-1) - 1) * .5
        collar_prior = F.relu(np.cos(.30) - cosine).mean()
        e = basis.transpose(-1, -2) @ local[:, 18:20] @ basis
        side_bend = e[..., 2, 0].square().mean()
        axial_elbow = e[..., 2, 1].square().mean()
        shape = rig.shape_loss(mesh)
        if iteration % 10 == 0:
            hits = refresh_collisions(mesh, rig.shoulder_faces, intersections)
        overlap = collision_loss(mesh, hits)
        shoulder_error = error.square().sum(-1)[:, :, 16:18][shoulder_valid].mean().sqrt()
        shoulder_keep = F.relu((shoulder_error - shoulder_before) / 3.).square()
        loss = data + .20 * retain + .16 * time + 1.40 * collar_prior + .42 * side_bend + .18 * axial_elbow
        loss += 1.85 * shape[:2].sum() + .75 * shape[2:].sum() + .035 * (angular / .55).square().mean()
        loss += .45 * overlap + 2.0 * shoulder_keep
        if iteration % 20 == 0 or iteration == STEPS:
            state = dict(step=iteration, loss=float(loss.detach()), pixels=float(data.detach()),
                         joint_keep=float(retain.detach()), surface=shape.detach().tolist(),
                         collar=float(collar_prior.detach()), overlap=float(overlap.detach()),
                         shoulder_rmse=float(shoulder_error.detach()), collision_pairs=len(hits[0]))
            trace.append(state)
            print(state, flush=True)
        if iteration < STEPS:
            optim.zero_grad()
            loss.backward()
            assert all(torch.isfinite(p.grad).all() for p in (step, shift))
            optim.step()
            if iteration in (112, 166):
                for group in optim.param_groups:
                    group['lr'] *= .45
    return local.detach().numpy(), (translation + shift).detach().numpy(), trace


def render(vertices, faces, frames, old, proof, stem):
    basis, origin = np.array(proof['basis']), np.array(proof['origin'])
    groups = {label: OUT / label for label in ('refined', 'comparison')}
    paths = {label: [] for label in groups}
    for folder in groups.values():
        folder.mkdir(exist_ok=True)
    for frame, verts in zip(frames, vertices):
        key = f'robo{frame:04d}.jpg'
        new = []
        for side, direction in (('Front', np.eye(3)), ('Side', view.SIDE)):
            mesh = (verts @ basis - origin) @ direction
            bar = np.full((34, view.W, 3), 42, np.uint8)
            cv2.putText(bar, f'v7 whole-body refinement | {side}', (15, 23), cv2.FONT_HERSHEY_SIMPLEX,
                        .55, (246,) * 3, 1, cv2.LINE_AA)
            new.append(np.vstack((bar, view.panel(mesh, faces, proof['scale_px_per_m']))))
        new = np.hstack(new)
        before = cv2.imread(str(old / 'frames' / key))
        assert before is not None and before.shape == new.shape
        for name, image in (('refined', new), ('comparison', np.vstack((before, new)))):
            path = groups[name] / key
            assert cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 94])
            paths[name].append(path)
    encoder = load('clip_encoder', 'runs/2026-12-02_video003_v8h_temporal/encode.py')
    encoder.OUT = OUT
    bins = Path(read(ROOT / 'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    return {name: encoder.encode(bins, f'{stem}_{name}', files, np.array(proof['timing_ticks']),
                                  proof['video']['stream']['duration_ts']) for name, files in paths.items()}


def audit_metrics(rig, base, translation, xy, stereo, valid, calibration, camera, verts, count):
    joints = rig.forward(tensor(base), tensor(translation))
    pixels = torch.linalg.vector_norm(project(joints, stereo, calibration) - xy, dim=-1).numpy()
    def pixels_for(ids):
        return float(np.sqrt(np.mean(pixels[:, :, ids][valid.numpy()[:, :, ids]] ** 2)))
    world = transform(joints, camera[:, :3, :3], camera[:, :3, 3]).numpy()
    accel = world[2:] - 2 * world[1:-1] + world[:-2]
    collar_deg = np.rad2deg(Rotation.from_matrix(base[:, 13:15].reshape(-1, 3, 3)).magnitude())
    return dict(reprojection_rmse_px=pixels_for(list(range(22))),
                shoulder_rmse_px=pixels_for([16, 17]), elbow_rmse_px=pixels_for([18, 19]),
                body_acceleration_rms_mm=float(1000*np.sqrt(np.mean(np.sum(accel ** 2, axis=-1)))),
                surface=rig.patch_metrics(verts, count), collar_angle_deg=collar_deg.reshape(-1, 2).tolist())


def main():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    renderer = load('body_v7', 'runs/2026-12-10_robomocap_v7_official22_video/render.py')
    proof = read(PREV / 'verification.json')
    assert sha(ROOT / proof['video']['path']) == proof['video']['sha256']
    source = renderer.SOURCE
    window = read(source / 'window.json')
    frames = [r['left_frame'] for r in window['pairs']]
    keys = [r['pair'] for r in window['pairs']]
    assert frames == proof['frame_ids']
    archive = renderer.body_track(keys, read(source / 'projection_summary.json'))
    body, root, correction, trans, beta = archive[:5]
    camera_path = source / window['session'] / 'cameras/poses.npz'
    assert sha(camera_path) == proof['camera_sha256']
    with np.load(camera_path, allow_pickle=False) as saved:
        cameras = saved['T_world_left_eye'][frames].astype(float)
    model_path = ROOT.parent / 'EgoSMPLX/common/utils/human_model_files/smplx/SMPLX_NEUTRAL.npz'
    assert sha(model_path) == proof['neutral_sha256']
    layer = smplx.SMPLX(str(model_path), gender='neutral', num_betas=10,
                        use_pca=False, flat_hand_mean=False).eval()
    rig = Body(layer)
    raw = renderer.mesh(layer, *archive[:5])
    effective = rotations(tensor(correction)) @ rotations(tensor(root))
    base = torch.cat((effective[:, None], rotations(tensor(body))), dim=1)
    _, initial = rig.forward(base, tensor(trans), surface=True)
    np.testing.assert_allclose(initial.numpy(), raw[:, rig.vertices], atol=3e-6, rtol=0)
    xy, stereo, valid, calibration = observations(source, keys)
    sys.path.insert(0, str(ROOT / 'runss/2026-12-02_golden_d_v9h'))
    sys.path.insert(0, str(ROOT / 'runs/2026-11-23_floor24_intersections'))
    from collision_cpu import intersections
    local, translation, trace = refine(rig, base, tensor(trans), xy, stereo, valid, calibration,
                                       tensor(cameras), intersections)
    assert np.array_equal(local[:, 20:22], base[:, 20:22].numpy())
    angles = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 22, 3).astype(np.float32)
    result = renderer.mesh(layer, angles[:, 1:], angles[:, 0], np.zeros_like(correction), translation, beta)
    score_file = OUT / 'optimized_body.npz'
    np.savez_compressed(score_file, body_pose=angles[:, 1:], global_orient=angles[:, 0],
                        transl=translation, betas=beta, frames=frames)
    metrics = {
        'v7': audit_metrics(rig, base.numpy(), trans, xy, stereo, valid, calibration, tensor(cameras), raw, intersections),
        'refined': audit_metrics(rig, local, translation, xy, stereo, valid, calibration, tensor(cameras), result, intersections),
    }
    write(OUT / 'metrics.json', metrics)
    print('Finished body and surface verification.', flush=True)
    world = result @ cameras[:, :3, :3].transpose(0, 2, 1) + cameras[:, None, :3, 3]
    videos = render(world, rig.faces, frames, PREV, proof, 'robomocap_v7_fullbody')
    write(OUT / 'verification.json', dict(frames=frames, original=proof['video'], videos=videos,
          metrics=metrics, objective_trace=trace, observations_in_frame=int(valid.sum()),
          source_archive=archive[6], output_pose_sha256=sha(score_file), unchanged_local_wrist=True,
          camera_sha256=sha(camera_path), model_sha256=sha(model_path), exit_status=0))
    print('Both complete videos match the source presentation timestamps.', flush=True)


if __name__ == '__main__':
    main()
