"""Check whether blending local shoulder skinning reduces the remaining folds."""
from pathlib import Path
import sys

import cv2
import numpy as np
import smplx
from smplx.lbs import batch_rigid_transform
import torch

import refine
from egosmplx_pipeline.io import read, sha, write


ROOT = refine.ROOT
OUT = ROOT / 'outputs/robomocap_v7_fullbody_surface_20261211'
GEOMETRY = refine.OUT


def smooth(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def statistics(patches):
    return dict(crossing_sum=[sum(p['crossing_pairs']) for p in patches],
                last_crossings=[p['crossing_pairs'][-1] for p in patches],
                last_fold_p95_deg=[p['fold_p95_deg'][-1] for p in patches])


def crossing_depths(meshes, patches, intersections):
    def straddle(sample, plane):
        normal = np.cross(plane[:, 1] - plane[:, 0], plane[:, 2] - plane[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
        dist = ((sample - plane[:, :1]) * normal[:, None]).sum(-1)
        return np.minimum(dist.max(-1), -dist.min(-1)).clip(0)

    result = {}
    for name, vertices in meshes.items():
        measured = []
        for faces, _, _ in patches:
            pairs = intersections(vertices, faces)
            a, b = vertices[faces[pairs]].transpose(1, 0, 2, 3)
            depth = np.minimum(straddle(a, b), straddle(b, a)) * 1000
            measured.append(dict(pairs=len(depth), over_0p6mm=int((depth > .6).sum()),
                                 max_mm=float(depth.max()) if len(depth) else 0.))
        result[name] = measured
    return result


def main():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    geometry = read(GEOMETRY / 'verification.json')
    path = GEOMETRY / 'optimized_body.npz'
    assert sha(path) == geometry['output_pose_sha256']
    proof = read(refine.PREV / 'verification.json')
    renderer = refine.load('v7_body_skin', 'runs/2026-12-10_robomocap_v7_official22_video/render.py')
    skin = refine.load('local_dual_quaternion_skin', 'runs/2026-11-29_video004_local_wrist_skinning/audit.py')
    sys.path.insert(0, str(ROOT / 'runss/2026-12-02_golden_d_v9h'))
    from collision_cpu import intersections
    model = ROOT.parent / 'EgoSMPLX/common/utils/human_model_files/smplx/SMPLX_NEUTRAL.npz'
    assert sha(model) == geometry['model_sha256']
    layer = smplx.SMPLX(str(model), gender='neutral', num_betas=10,
                        use_pca=False, flat_hand_mean=False).eval()
    rig = refine.Body(layer)
    with np.load(path, allow_pickle=False) as data:
        body, roots, translation, beta, frames = (data[k] for k in (
            'body_pose', 'global_orient', 'transl', 'betas', 'frames'))
    assert frames.tolist() == geometry['frames'] == proof['frame_ids']
    linear = renderer.mesh(layer, body, roots, np.zeros_like(roots), translation, beta)
    local = refine.rotations(refine.tensor(np.concatenate((roots[:, None], body), axis=1)))
    full = torch.cat((local, rig.hand_and_face[None].expand(len(local), -1, -1, -1)), dim=1)
    with torch.no_grad():
        _, transforms = batch_rigid_transform(full, rig.rest[None].expand(len(full), -1, -1), layer.parents)
        features = (full[:, 1:] - torch.eye(3)).reshape(len(full), -1)
    diffs = np.zeros_like(linear)
    template = rig.template.numpy()
    rest = rig.rest.numpy()
    weights = rig.weights.numpy()
    for s, shoulder in enumerate((16, 17)):
        region = np.linalg.norm(template - rest[shoulder], axis=1)
        own = weights[:, [13 + s, shoulder, 18 + s]].sum(-1)
        blend = smooth((.178 - region) / .065) * smooth((own - .16) / .40)
        mask = blend > 0
        dirs = layer.posedirs.reshape(486, -1, 3)[:, mask, :].reshape(486, -1)
        corrections = (features @ dirs).reshape(len(full), -1, 3).numpy()
        for i, corrected in enumerate(corrections):
            q = skin.dqs(template[mask] + corrected, weights[mask], transforms[i].numpy(), shoulder)
            diffs[i, mask] += blend[mask, None] * (q + translation[i] - linear[i, mask])
    assert np.isfinite(diffs).all()
    originals = statistics(geometry['metrics']['v7']['surface'])
    start = statistics(geometry['metrics']['refined']['surface'])
    source = renderer.SOURCE
    window = read(source / 'window.json')
    keys = [r['pair'] for r in window['pairs']]
    original = renderer.body_track(keys, read(source / 'projection_summary.json'))
    raw = renderer.mesh(layer, *[a[-1:] for a in original[:5]])[0]
    depths = crossing_depths({'v7': raw, 'optimized': linear[-1]}, rig.patches, intersections)
    options = {}
    for scale in (.4, .7, 1.):
        mesh = linear + scale * diffs
        report = statistics(rig.patch_metrics(mesh, intersections))
        print(scale, report, flush=True)
        options[str(scale)] = report
    # One gain is used on the entire clip. Select only options that improve both
    # shoulder intersection totals and the worst frame relative to the input.
    acceptable = {s: m for s, m in options.items()
                  if all(x <= y for x, y in zip(m['crossing_sum'][:2], originals['crossing_sum'][:2]))
                  and all(x <= y for x, y in zip(m['last_crossings'][:2], originals['last_crossings'][:2]))
                  and sum(m['last_crossings'][:2]) < sum(start['last_crossings'][:2])}
    report = dict(geometry_sha256=sha(GEOMETRY / 'verification.json'), source_pose_sha256=sha(path),
                  v7=originals, optimized=start, last_frame_crossing_depths=depths,
                  candidates=options, chosen_gain=None, exit_status=0)
    if acceptable:
        choice = min(acceptable, key=lambda s: sum(acceptable[s]['last_crossings'][:2]))
        mesh = linear + float(choice) * diffs
        report.update(chosen_gain=float(choice), mesh_surface=rig.patch_metrics(mesh, intersections))
        camera = renderer.SOURCE / window['session'] / 'cameras/poses.npz'
        assert sha(camera) == proof['camera_sha256']
        with np.load(camera, allow_pickle=False) as data:
            cameras = data['T_world_left_eye'][frames].astype(float)
        world = mesh @ cameras[:, :3, :3].transpose(0, 2, 1) + cameras[:, None, :3, 3]
        refine.OUT = OUT
        report['videos'] = refine.render(world, rig.faces, frames, refine.PREV, proof, 'robomocap_v7_fullbody_surface')
    write(OUT / 'verification.json', report)


if __name__ == '__main__':
    main()
