"""Measure camera-fit and surface changes and render the same view for each spine start."""
import argparse
import sys

import cv2
import numpy as np
import torch

from fit_spine import OPTIONS, load_baseline, prev, result_paths
from predict import CAMERAS, KEYS, RUN, read, sha, write
from score_spine import chest_edges, mesh_folds, metrics, reconstruct, rotation, spine_terms

sys.path.insert(0, str(RUN.parent / '2026-11-30_v7_rw_torso_prior'))
from prior import NATIVE, twist

sys.path.insert(0, str(RUN.parent / '2026-11-25_real001_golden_d_v3'))
from render_result import free_render
from spine_smooth import SPINE

CAPTIONS = dict(baseline='Original v7', refit='v7 restart', left='EgoSMPLX cam3', right='EgoSMPLX cam4')


def projection_rmse(projections, group):
    stats = [eye[group] for p in projections for eye in p.values()]
    return float(np.sqrt(sum(v['sq'] for v in stats) / sum(v['n'] for v in stats)))


def save(path, image):
    ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    assert ok
    with path.open('xb') as stream:
        stream.write(data.tobytes())
    return dict(file=path.relative_to(RUN).as_posix(), sha256=sha(path),
                size=[int(image.shape[1]), int(image.shape[0])])


def caption(image, label):
    padded = cv2.copyMakeBorder(image, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(245, 245, 245))
    cv2.putText(padded, label, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, .51, (35, 35, 35), 1, cv2.LINE_AA)
    return padded


def render(case, meshes, params, faces, patch):
    modified = case['winner']
    root = rotation(torch.as_tensor(params['global0']).float()).numpy()
    side = rotation(torch.tensor([0., np.pi / 2, 0.])).numpy()
    bases = (root, root @ side)
    reference = [meshes['baseline'] @ basis for basis in bases]
    centers = [(q.min(0) + q.max(0)) / 2 for q in reference]
    fit = min(min(298 / np.ptp(q[:, 0]), 435 / np.ptp(q[:, 1])) for q in reference)
    chest_view = root @ rotation(torch.tensor([0., np.deg2rad(35.), 0.]).float()).numpy()
    chest_center = (meshes['baseline'][patch] @ chest_view).mean(0)
    columns = []
    for label in OPTIONS:
        cells = []
        for i, (view, basis) in enumerate(zip(('front', 'side'), bases)):
            v = meshes[label]
            img = free_render(v, faces, basis, centers[i], fit)
            mark = ' *' if label == modified else ''
            rmse = case['scores'][label]['body_rmse_px']
            cells.append(caption(img, f'{CAPTIONS[label]}{mark} | {view} | {rmse:.1f}px'))
        close = free_render(meshes[label], faces, chest_view, chest_center, 800)[132:346]
        cells.append(caption(close, f'{CAPTIONS[label]} | chest'))
        columns.append(np.vstack(cells))
    return np.hstack(columns)


def main(stage):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    rows, params, _, sources = load_baseline()
    path, fit_record = result_paths(stage)
    detail = read(fit_record)
    assert detail['sources'] == sources and detail['exit_status'] == 0
    assert detail['parameters_sha256'] == sha(path)
    assert detail['prediction_sha256'] == sha(RUN / 'evidence/prediction.json')
    with np.load(path) as stored:
        poses = {k: stored[k] for k in OPTIONS}
    assert np.array_equal(poses['baseline'], params['body_pose'])
    model, camera = prev.ref.common.setup_model()
    layer = model.layer['neutral']
    faces = np.asarray(model.face)
    cameras = [camera(p) for p in CAMERAS]
    adapters = [read(p)['input_adapter'] for p in CAMERAS]
    triangles, neighbours = chest_edges(layer, faces)
    patch = np.unique(triangles)
    archive_path = RUN.parent / '2026-11-29_video34_dv3_wrist_gated/evidence/results.json'
    archive = read(archive_path)
    results = [dict(r, scores={}) for r in detail['rows']]
    meshes = {}
    baseline_rotation = rotation(torch.from_numpy(poses['baseline'][:, SPINE]).float())
    _, chest0 = spine_terms(torch.from_numpy(poses['baseline'][:, SPINE]).float())
    for label, pose in poses.items():
        assert np.array_equal(np.delete(pose, SPINE, axis=1), np.delete(params['body_pose'], SPINE, axis=1))
        joints, vertices = reconstruct(layer, pose, params)
        meshes[label] = vertices
        fold = np.percentile(mesh_folds(vertices, triangles, neighbours), 90, axis=1)
        twist_deg = np.rad2deg(twist(torch.as_tensor(joints[:, NATIVE]).double()).numpy())
        local = torch.as_tensor(pose[:, SPINE]).float()
        rotations = rotation(local)
        spine_change = np.rad2deg(torch.acos((((rotations * baseline_rotation).sum((2, 3)) - 1) / 2).clamp(-1., 1.)).numpy())
        _, chest = spine_terms(local)
        chest_change = np.rad2deg(torch.acos((((chest * chest0).sum((1, 2)) - 1) / 2).clamp(-1., 1.)).numpy())
        joint_update = np.rad2deg(local.numpy())
        for i, case in enumerate(results):
            point_rmse = metrics.reprojection(joints[i], rows[i], cameras, adapters)
            shift = 1000 * np.linalg.norm(vertices[i, patch] - meshes['baseline'][i, patch], axis=-1)
            score = dict(reprojection=point_rmse, body_rmse_px=projection_rmse([point_rmse], 'body'),
                         torso_rmse_px=projection_rmse([point_rmse], 'torso'), twist_deg=float(twist_deg[i]),
                         spine_axis_angle_deg=joint_update[i].tolist(),
                         spine_change_deg=spine_change[i].tolist() if label != 'baseline' else [0., 0., 0.],
                         chest_rotation_change_deg=float(chest_change[i]) if label != 'baseline' else 0.,
                         chest_vertex_mean_shift_mm=float(shift.mean()), chest_vertex_max_shift_mm=float(shift.max()),
                         chest_fold_p90_deg=float(fold[i]), head_target_residual_mm=float(
                             1000 * np.linalg.norm(joints[i, 15] - rows[i]['head_position'])))
            case['scores'][label] = score
            if label == 'baseline':
                ref = archive['cases'][case['pair']]
                assert abs(score['body_rmse_px'] - ref['rmse_px']) < .01
                assert sum(eye['body']['n'] for eye in point_rmse.values()) == ref['observation_count']

    def summarize(labels):
        scores = [case['scores'][label] for case, label in zip(results, labels)]
        average = ('head_target_residual_mm', 'chest_fold_p90_deg', 'chest_rotation_change_deg', 'chest_vertex_mean_shift_mm')
        return dict(body_rmse_px=projection_rmse([s['reprojection'] for s in scores], 'body'),
                    torso_rmse_px=projection_rmse([s['reprojection'] for s in scores], 'torso'),
                    **{key: float(np.mean([s[key] for s in scores])) for key in average})

    summary = {label: summarize([label] * len(results)) for label in OPTIONS}
    summary['best_network'] = summarize([r['best_network'] for r in results])
    summary['selected'] = summarize([r['winner'] for r in results])
    winners = {label: sum(r['winner'] == label for r in results) for label in OPTIONS}
    seeds = [rotation(torch.deg2rad(torch.tensor(detail['controls'][side]['input_spine_axis_angle_deg'])))
             for side in ('left', 'right')]
    cosine = ((seeds[0] * seeds[1]).sum((2, 3)) - 1) / 2
    disagreement = torch.rad2deg(torch.acos(cosine.clamp(-1, 1)))
    assets = RUN / ('assets' if stage == 'short' else f'assets/{stage}')
    assets.mkdir(parents=True, exist_ok=True)
    assert [c['pair'] for c in results] == KEYS
    for i, case in enumerate(results):
        case['eye_seed_disagreement_deg'] = disagreement[i].tolist()
        image = render(case, {k: v[i] for k, v in meshes.items()}, {k: v[i] for k, v in params.items()}, faces, patch)
        case['asset'] = save(assets / f"{case['pair']}.jpg", image)
    name = 'results.json' if stage == 'short' else f'results_{stage}.json'
    write(RUN / 'evidence' / name, dict(cases=results, summary=summary,
          fit_sha256=sha(fit_record), chest_edges=len(neighbours),
          reference_report_sha256=sha(archive_path), baseline_verified=True, winners=winners,
          input_eye_seed_mean_disagreement_deg=disagreement.mean(0).tolist(),
          exit_status=0))
    for k, v in summary.items():
        print(k, v)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('short', 'extended', 'polish'), default='short')
    main(parser.parse_args().stage)
