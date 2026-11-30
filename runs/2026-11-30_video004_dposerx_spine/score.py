"""Compare the real Video 004 fits and render aligned views of the resulting meshes."""
import argparse
import sys

import cv2
import numpy as np
import torch

from dposer_prior import EVIDENCE, OUT, RUN, SPINE
from egosmplx_pipeline.io import read, sha, write

sys.path.insert(0, str(RUN.parent / '2026-11-30_video004_v7_network_spine'))
from fit_spine import CAMERAS, KEYS, load_baseline, prev
from score_spine_video import (NATIVE, caption, chest_edges, free_render, mesh_folds, metrics, projection_rmse,
                               reconstruct, rotation, spine_terms, twist)

MODES = ('baseline', 'control', 'rerank_weak', 'rerank_strong', 'weak', 'strong')
PANELS = {'baseline': 'v7', 'rerank_strong': 'DPoser rerank 0.005', 'weak': 'DPoser fit 0.001',
          'strong': 'DPoser fit 0.005'}


def render(case, meshes, global_orientation, faces, patch):
    axes = rotation(torch.as_tensor(global_orientation).float()).numpy()
    basis = [axes @ rotation(torch.tensor([0., np.deg2rad(a), 0.]).float()).numpy()
             for a in (0., 90., 35.)]
    reference = [meshes['baseline'] @ v for v in basis]
    centers = [(v.min(0) + v.max(0)) / 2 for v in reference[:2]] + [reference[2][patch].mean(0)]
    scale = min(min(298 / np.ptp(v[:, 0]), 435 / np.ptp(v[:, 1])) for v in reference[:2])
    columns = []
    for label, text in PANELS.items():
        rows = []
        score = case['modes'][label]
        for i, view in enumerate(('front', 'side', 'chest')):
            image = free_render(meshes[label], faces, basis[i], centers[i], scale if i < 2 else 800)
            if i == 2:
                image = image[132:346]
                legend = f'Chest fold P90 {score["chest_fold_deg"]:.2f} deg'
            else:
                legend = f'{text} | {view} | {score["body_rmse_px"]:.1f}px'
            rows.append(caption(image, legend))
        columns.append(np.vstack(rows))
    return np.hstack(columns)


def main(matched):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    from score_spine_video import RUN as previous
    original = read(previous / 'evidence/results_polish.json')
    by_case = {r['pair']: r for r in original['cases']}
    rows, params, _, source = load_baseline()
    suffix = '_matched' if matched else ''
    fit_path = EVIDENCE / f'fit{suffix}.json'
    fit = read(fit_path)
    ranking = read(EVIDENCE / 'rerank.json')
    path = OUT / f'poses{suffix}.npz'
    assert sha(path) == fit['poses_sha256'] and source == fit['inputs']['source']
    with np.load(path) as f:
        poses = {name: f[name] for name in MODES}
    assert np.array_equal(poses['baseline'], params['body_pose'])
    model, camera = prev.ref.common.setup_model()
    layer = model.layer['neutral']
    faces = np.asarray(model.face)
    triangles, edges = chest_edges(layer, faces)
    patch = np.unique(triangles)
    cameras = [camera(p) for p in CAMERAS]
    adapters = [read(p)['input_adapter'] for p in CAMERAS]
    cases = [dict(pair=key, modes={}) for key in KEYS]
    meshes = {}
    rest = torch.from_numpy(poses['baseline'][:, SPINE]).float()
    rotation0 = rotation(rest)
    _, chest0 = spine_terms(rest)
    for label, pose in poses.items():
        assert np.array_equal(np.delete(pose, SPINE, 1), np.delete(params['body_pose'], SPINE, 1))
        joints, vertices = reconstruct(layer, pose, params)
        meshes[label] = vertices
        local = torch.from_numpy(pose[:, SPINE]).float()
        _, chest = spine_terms(local)
        folds = np.percentile(mesh_folds(vertices, triangles, edges), 90, axis=1)
        twist_deg = np.rad2deg(twist(torch.as_tensor(joints[:, NATIVE]).double()).numpy())
        joint_angles = torch.rad2deg(torch.acos((((rotation(local) * rotation0).sum((-2, -1)) - 1) / 2).clamp(-1, 1)))
        angle = torch.rad2deg(torch.acos((((chest * chest0).sum((-2, -1)) - 1) / 2).clamp(-1, 1)))
        for i, (case, row) in enumerate(zip(cases, rows)):
            projection = metrics.reprojection(joints[i], row, cameras, adapters)
            chest_shift = 1000 * np.linalg.norm(vertices[i, patch] - meshes['baseline'][i, patch], axis=-1)
            selected = label
            if label.startswith('rerank_'):
                strength = label.split('_')[1]
                selected = ranking['rankings'][strength]['selected'][i]
            if label in fit['fit']:
                audit = fit['fit'][label]['audit']
                base_loss = fit['fit'][label]['base_loss'][i]
            else:
                audit = ranking['scores'][selected]['audit']
                base_loss = ranking['base_losses'][selected][i]
            score = dict(reprojection=projection, body_rmse_px=projection_rmse([projection], 'body'),
                         torso_rmse_px=projection_rmse([projection], 'torso'), chest_fold_deg=float(folds[i]),
                         twist_deg=float(twist_deg[i]), chest_shift_mm=float(chest_shift.mean()),
                         chest_change_deg=0. if label == 'baseline' else float(angle[i]),
                         local_rotation_change_deg=[0., 0., 0.] if label == 'baseline' else joint_angles[i].tolist(),
                         head_target_residual_mm=float(1000 * np.linalg.norm(joints[i, 15]-row['head_position'])),
                         prior_audit_spine=float(audit['spine'][i]), prior_audit_body=float(audit['body'][i]),
                         prior_audit_spine_mc_standard_error=float(audit['spine_mc_standard_error'][i]),
                         v7_loss=base_loss)
            if label == 'baseline' or label.startswith('rerank_'):
                archived = by_case[case['pair']]['scores'][selected]
                assert abs(score['body_rmse_px'] - archived['body_rmse_px']) < 1e-6
                assert abs(score['chest_fold_deg'] - archived['chest_fold_p90_deg']) < 1e-6
                score['archived_candidate'] = selected
            case['modes'][label] = score

    summary = {}
    for label in MODES:
        selected = [r['modes'][label] for r in cases]
        report = {k: float(np.mean([s[k] for s in selected])) for k in
                  ('chest_fold_deg', 'chest_shift_mm', 'chest_change_deg', 'head_target_residual_mm',
                   'prior_audit_spine', 'prior_audit_body', 'v7_loss')}
        aggregate = [s['reprojection'] for s in selected]
        report.update(body_rmse_px=projection_rmse(aggregate, 'body'), torso_rmse_px=projection_rmse(aggregate, 'torso'),
                      folds_better_than_baseline=sum(s['chest_fold_deg'] < r['modes']['baseline']['chest_fold_deg'] - .01
                                                    for s,r in zip(selected, cases)),
                      folds_worse_than_baseline=sum(s['chest_fold_deg'] > r['modes']['baseline']['chest_fold_deg'] + .01
                                                    for s,r in zip(selected, cases)))
        summary[label] = report
        print(label, report, flush=True)
    assets = RUN / ('assets/matched' if matched else 'assets')
    assets.mkdir(parents=True, exist_ok=True)
    for i, case in enumerate(cases):
        image = render(case, {k: v[i] for k,v in meshes.items()}, params['global0'][i], faces, patch)
        asset = assets / f'{case["pair"]}.jpg'
        ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        assert ok
        with asset.open('xb') as f:
            f.write(encoded.tobytes())
        case['asset'] = dict(file=asset.relative_to(RUN).as_posix(), sha256=sha(asset),
                             size=[image.shape[1], image.shape[0]])
    write(EVIDENCE / f'results{suffix}.json', dict(cases=cases, summary=summary,
          fit_sha256=sha(fit_path), rerank_sha256=sha(EVIDENCE / 'rerank.json'),
          chest_edges=len(edges), fit_parts_frozen=True, exit_status=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matched-noise', action='store_true')
    main(parser.parse_args().matched_noise)
