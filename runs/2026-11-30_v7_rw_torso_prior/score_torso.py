"""Score official RW torso twist and render matching front/side views on Video 003."""
import argparse
import sys

import cv2
import numpy as np
import torch

from fit_torso import VIDEO, WEIGHTS, load_case
from prior import EVIDENCE, NATIVE, OUT, RUN, Prior, describe, read, sha, twist, wrap, write
from score_spine import (SHARDS, SPINE, STEPS, chest_edges, mesh_folds, metrics, prev, previous,
                         reconstruct, rotation, spine_terms)

MODES = ('baseline', *WEIGHTS)


def score_batch(index, camera, layer, triangles, neighbours, truth=None, reference=None):
    rows, params, _, paths, sources = load_case(index)
    folder = OUT / index
    fit = read(folder / 'fit.json')
    poses_path = folder / 'poses.npz'
    assert fit['sources'] == sources and fit['steps'] == STEPS and fit['exit_status'] == 0
    assert fit['pose_sha256'] == sha(poses_path)
    assert fit['bank_sha256'] == read(EVIDENCE / 'training.json')['bank_sha256']
    assert [r['pair'] for r in rows] == [r['pair'] for r in fit['rows']]
    with np.load(poses_path) as archive:
        poses = {k: archive[k] for k in MODES}
    assert np.array_equal(poses['baseline'], params['body_pose'])
    common = prev.ref.common
    native = np.asarray(common.NATIVE_IDS)
    obs = common.OBS
    targets = None
    if truth is not None:
        indices = [common.NATIVE_IDS.index(j) for j in NATIVE]
        truth_points = np.asarray([truth[r['pair']]['gt'] for r in rows])
        targets = np.rad2deg(twist(torch.as_tensor(truth_points[:, indices])).numpy())
    cameras = [camera(p) for p in paths()]
    adapters = [read(p)['input_adapter'] for p in paths()]
    records = [dict(pair=r['pair'], context=fit['rows'][i], scores={}) for i, r in enumerate(rows)]
    meshes = {}
    _, initial_chest = spine_terms(torch.from_numpy(params['body_pose'][:, SPINE]).float())
    for label, pose in poses.items():
        assert np.array_equal(np.delete(pose, SPINE, axis=1), np.delete(params['body_pose'], SPINE, axis=1))
        joints, vertices = reconstruct(layer, pose, params)
        meshes[label] = vertices
        angle = np.rad2deg(twist(torch.as_tensor(joints[:, NATIVE])).numpy())
        folds = np.percentile(mesh_folds(vertices, triangles, neighbours), 90, axis=1)
        flexion, chest = spine_terms(torch.from_numpy(pose[:, SPINE]).float())
        chest_cos = ((chest * initial_chest).sum((1, 2)) - 1) / 2
        chest_change = np.rad2deg(np.arccos(chest_cos.numpy().clip(-1, 1)))
        local = np.rad2deg(np.linalg.norm(pose[:, SPINE], axis=-1))
        changes = abs(np.rad2deg(np.diff(flexion.numpy(), axis=1))).mean(1)
        for i, (row, record) in enumerate(zip(rows, records)):
            pair = row['pair']
            score = dict(twist_deg=float(angle[i]), front_chest_fold_p90_deg=float(folds[i]),
                         spine_rot_deg=local[i].tolist(), adjacent_flexion_difference_deg=float(changes[i]),
                         net_chest_change_deg=0. if label == 'baseline' else float(chest_change[i]),
                         reprojection=metrics.reprojection(joints[i], row, cameras, adapters))
            if label == 'baseline':
                assert abs(score['twist_deg'] - fit['rows'][i]['baseline_twist_deg']) < .01
            if targets is not None:
                target = targets[i]
                score['twist_error_deg'] = float(np.rad2deg(wrap(np.deg2rad(angle[i] - target))))
                values = metrics.metrics.pose_score(joints[i], reference[pair], truth_points[i, obs], native[obs])
                score.update(values)
                record.update(subject=truth[pair]['subject'], official_twist_deg=float(target))
            record['scores'][label] = score
    return records, fit, meshes, params


def summarize(records, truth):
    report = {}
    for label in MODES:
        scores = [r['scores'][label] for r in records]
        data = {key: float(np.mean([s[key] for s in scores])) for key in
                ('front_chest_fold_p90_deg', 'net_chest_change_deg', 'adjacent_flexion_difference_deg')}
        angles = np.array([s['twist_deg'] for s in scores])
        baseline = np.array([r['scores']['baseline']['twist_deg'] for r in records])
        centers = np.array([r['context']['center_deg'] for r in records])
        data['twist_change_mae_deg'] = float(np.rad2deg(abs(wrap(np.deg2rad(angles - baseline)))).mean())
        data['gap_to_prior_center_mae_deg'] = float(np.rad2deg(abs(wrap(np.deg2rad(angles - centers)))).mean())
        for group in ('body', 'torso'):
            views = [eye[group] for s in scores for eye in s['reprojection'].values()]
            data[f'{group}_reprojection_px'] = float(np.sqrt(sum(v['sq'] for v in views) / sum(v['n'] for v in views)))
        if truth:
            error = np.array([s['twist_error_deg'] for s in scores])
            clear = [r for r in records if abs(r['official_twist_deg']) >= 10]
            data.update(twist_mae_deg=float(abs(error).mean()), twist_abs_p90_deg=float(np.percentile(abs(error), 90)),
                        twist_bias_deg=float(error.mean()), sign_total=len(clear),
                        sign_correct=sum(bool(np.sign(r['official_twist_deg']) == np.sign(r['scores'][label]['twist_deg']))
                                         for r in clear),
                        clear_twist_mae_deg=float(np.mean([abs(r['scores'][label]['twist_error_deg']) for r in clear]))
                        if clear else None)
            data.update({key: float(np.mean([s[key] for s in scores])) for key in ('pa_mm', 'nonpa_mm', 'head_mm')})
            data['rmse_mm'] = float(np.sqrt(np.mean(np.array([s['joint_errors_mm'] for s in scores])**2)))
        report[label] = data
    return report


def score_centers(rows, official, common):
    ids = [common.NATIVE_IDS.index(j) for j in NATIVE]
    points = np.asarray([official[r['pair']]['gt'] for r in rows])[:, ids]
    features, official_twist = describe(torch.as_tensor(points))
    path = OUT / 'neighbours.npz'
    assert sha(path) == read(EVIDENCE / 'training.json')['bank_sha256']
    with np.load(path) as bank:
        prior = Prior(bank)
    official_context_center, _, _ = prior.predict(features)
    model_context_center = np.deg2rad([r['context']['center_deg'] for r in rows])
    return {source: float(np.rad2deg(abs(wrap(center - official_twist))).mean())
            for source, center in [('v7_context_mae_deg', model_context_center),
                                   ('official_context_mae_deg', official_context_center)]}


def video_images(records, meshes, params, faces):
    sys.path.insert(0, str(RUN.parent / '2026-11-25_real001_golden_d_v3'))
    from render_result import free_render
    assets = RUN / 'assets'
    assets.mkdir(exist_ok=True)
    results = {}
    for pair in ('v003_01', 'v003_05'):
        i = next(j for j, r in enumerate(records) if r['pair'] == pair)
        root = rotation(torch.from_numpy(params['global0'][i]).float()).numpy()
        turn = rotation(torch.tensor([0., np.pi / 2, 0.])).numpy()
        basis = [root, root @ turn]
        mesh0 = meshes['baseline'][i]
        views = [mesh0 @ b for b in basis]
        centers = [(q.min(0) + q.max(0)) / 2 for q in views]
        scale = min(min(298 / np.ptp(q[:, 0]), 435 / np.ptp(q[:, 1])) for q in views)
        tiles = []
        for label in MODES:
            captions = {'baseline': 'v7', 'refit': 'Refit', 'rw_soft': 'RW 0.001', 'rw_strong': 'RW 0.004'}
            images = []
            for name, b, c in zip(('front', 'side'), basis, centers):
                img = free_render(meshes[label][i], faces, b, c, scale)
                img = cv2.copyMakeBorder(img, 29, 0, 0, 0, cv2.BORDER_CONSTANT, value=(245, 245, 245))
                cv2.putText(img, f'{captions[label]} | {name}', (13, 21), cv2.FONT_HERSHEY_SIMPLEX,
                            .56, (35, 35, 35), 1, cv2.LINE_AA)
                images.append(img)
            tiles.append(np.vstack(images))
        image = np.hstack(tiles)
        path = assets / f'{pair}.jpg'
        ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 93])
        assert ok
        with path.open('xb') as stream:
            stream.write(encoded.tobytes())
        results[pair] = dict(file=f'assets/{path.name}', sha256=sha(path), resolution=list(reversed(image.shape[:2])))
    return results


def main(dataset):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model, camera = prev.ref.common.setup_model()
    layer = model.layer['neutral']
    faces = np.asarray(model.face)
    triangles, neighbours = chest_edges(layer, faces)
    if dataset == 'video003':
        rows, run, meshes, params = score_batch(dataset, camera, layer, triangles, neighbours)
        old = read(VIDEO / 'evidence/results.json')
        assert run['sources']['baseline_sha256'] == old['selected_sha256']
        summary = summarize(rows, False)
        assert abs(summary['baseline']['body_reprojection_px'] - old['aggregate']['rmse_px']) < .01
        assets = video_images(rows, meshes, params, faces)
        write(EVIDENCE / 'video003.json', dict(rows=rows, summary=summary, execution=run, assets=assets,
                                              same_baseline_reprojection=True, exit_status=0))
    else:
        receipt = read(previous.RUN / 'evidence/inputs.json')
        assert sha(previous.TRUTH) == receipt['truth']
        archived = prev.base.OUT / 'prepared.json'
        assert sha(archived) == receipt['archive_prepared']
        official = read(previous.TRUTH)
        refs = {r['pair']: np.asarray(r['head_position']) for r in read(archived)['items'] if r['condition'] == 'rw20000'}
        held_out = set(read(EVIDENCE / 'training.json')['test_subjects'])
        replay = read(OUT.parent / 'golden_d_v7_rw100/verification.json')
        baseline = {r['pair']: r for r in replay['rows']}
        rows, runs = [], []
        for shard in range(SHARDS):
            records, run, _, _ = score_batch(str(shard), camera, layer, triangles, neighbours, official, refs)
            rows.extend(records)
            runs.append(run)
        assert len(rows) == len(baseline) == 100 and len({r['pair'] for r in rows}) == len(rows)
        assert {r['subject'] for r in rows} == held_out
        for r in rows:
            for key in ('pa_mm', 'nonpa_mm'):
                assert abs(r['scores']['baseline'][key] - baseline[r['pair']][key]) < .01
        rows.sort(key=lambda r: r['pair'])
        summary = summarize(rows, True)
        subjects = {person: summarize([r for r in rows if r['subject'] == person], True) for person in sorted(held_out)}
        compared = {}
        control_error = np.array([abs(r['scores']['refit']['twist_error_deg']) for r in rows])
        for label in ('rw_soft', 'rw_strong'):
            error = np.array([abs(r['scores'][label]['twist_error_deg']) for r in rows])
            difference = error - control_error
            compared[label] = dict(improved_over_refit=int((difference < -.01).sum()),
                                   worse_than_refit=int((difference > .01).sum()),
                                   within_point_01=int((abs(difference) <= .01).sum()))
        centers = score_centers(rows, official, prev.ref.common)
        write(EVIDENCE / 'rw100.json', dict(rows=rows, summary=summary, by_subject=subjects, prior_centers=centers,
              compared_to_refit=compared, sources=dict(truth=receipt['truth'], baseline_verification=sha(OUT.parent / 'golden_d_v7_rw100/verification.json')),
              settings=dict(steps=STEPS, weights=WEIGHTS), execution=runs, same_baseline_metrics=True, exit_status=0))
    for label, row in summary.items():
        print(label, row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=('rw100', 'video003'))
    main(parser.parse_args().dataset)
