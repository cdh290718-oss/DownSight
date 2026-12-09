"""Capture the released v10h output and render it beside the archived baseline."""
import argparse
import hashlib
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from egosmplx_pipeline.golden_d_views import write_floor_views
from egosmplx_pipeline.io import read, sha, write


def select(root, out, adapter):
    sys.addaudithook(adapter.exclude_labels)
    stages, legacy = adapter.pipeline(root, out)
    legacy.arm_modules()
    sys.path.insert(0, str(stages.FAST))
    import fast_cpu

    manifest = read(root / 'configs/golden_d.2d-v10h.json')
    assert Path(fast_cpu.__file__).resolve() == root / manifest['implementation']
    selector_sha = next(item['sha256'] for item in manifest['locked_files']
                        if item['path'] == manifest['implementation'])
    assert sha(fast_cpu.__file__) == selector_sha
    official_select = fast_cpu.select
    results = []

    def capture(*args, **kwargs):
        final, receipt = official_select(*args, **kwargs)
        results.append((final.copy(), kwargs['case']['pack'], receipt['status']))
        return final, receipt

    fast_cpu.select = capture
    try:
        adapter.select_candidates(root, out, stages, legacy, 0, 0)
    finally:
        fast_cpu.select = official_select
    ((pose, pack, status),) = results
    pair = read(out / 'projection_evidence.json')['pair']
    row = read(out / 'rows' / f'{pair}.json')
    assert row['status'] == status
    assert row['pose_sha256'] == hashlib.sha256(pose.tobytes()).hexdigest()
    with (out / 'pose.npz').open('xb') as stream:
        np.savez_compressed(stream, pose=pose, global0=pack['global0'], betas=pack['betas'])


def render(root, archive, out, adapter):
    from scipy.spatial.transform import Rotation

    _, legacy = adapter.pipeline(root, out)
    source = legacy.arm_modules().src
    common = source.v3.ref.common
    model, _ = common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face, dtype=np.int32)
    ids = [common.NATIVE_IDS[i] for i in common.OBS]

    projection = read(out / 'projection_evidence.json')
    pair, frame = projection['pair'], projection['frames'][0]
    old = next(row for row in read(archive / 'comparison.json')['rows'] if row['frame'] == frame)
    new, = read(out / 'comparison.json')['rows']
    assert old['frame'] == new['frame'] and old['reference_index'] == new['reference_index']
    assert old['timestamp_s'] == new['timestamp_s'] == projection['dataset_time_s']
    original = archive / 'smoothing_20261209/verified_poses.npz'
    with np.load(original, allow_pickle=False) as track:
        i, = np.flatnonzero(track['frames'] == frame)
        pose0 = track['pose'][i]
        pack0 = {k: track[k][i] for k in ('global0', 'betas')}
    with np.load(out / 'pose.npz', allow_pickle=False) as fit:
        pose1 = fit['pose']
        pack1 = {k: fit[k] for k in ('global0', 'betas')}
    assert not np.any(pack0['betas']) and np.array_equal(pack0['betas'], pack1['betas'])
    assert hashlib.sha256(pose0.tobytes()).hexdigest() == old['pose_sha256']
    assert hashlib.sha256(pose1.tobytes()).hexdigest() == new['pose_sha256']
    vertex0, joints0 = source.mesh(layer, pose0, pack0)
    vertex1, joints1 = source.mesh(layer, pose1, pack1)
    old_scored = read(archive / 'rows' / f'{pair}.json')
    new_scored = read(out / 'rows' / f'{pair}.json')
    np.testing.assert_allclose(joints0[ids], old_scored['joints_left_m'], atol=2e-6, rtol=0)
    np.testing.assert_allclose(joints1[ids], new_scored['joints_left_m'], atol=2e-6, rtol=0)
    root_rotation = (Rotation.from_rotvec(pose0[21])
                     * Rotation.from_rotvec(pack0['global0'].reshape(3))).as_matrix()
    target = out / f'{pair}_v10h_compare.jpg'
    assert not target.exists()
    write_floor_views(target, {
        'v10h  /  Sapiens2 points': vertex0,
        'v10h  /  Official 2D points': vertex1,
    }, faces, root_rotation)
    drawn = cv2.imread(str(target))
    assert drawn is not None and drawn.size
    hands = read(out / 'evidence/hands.json')
    released = read(root / 'configs/golden_d.2d-v10h.json')
    metrics = ('pose_sha256', 'mpjpe_mm', 'pa_mpjpe_mm', 'joints_mm', 'joints_pa_mm',
               'knee_pred_deg', 'status', 'matched_hands', 'knee_ref_deg')
    write(out / 'render_evidence.json', dict(
        projection=projection,
        method=released['method_id'],
        selector_sha256=sha(root / released['implementation']),
        protocol_sha256=sha(out / 'body/0/protocol.json'),
        adapter_sha256=sha(out / 'run_v10h.py'),
        window_scorer_sha256=sha(out / 'score_window.py'),
        pose_archive_sha256=sha(original),
        fit_beta=pack1['betas'].tolist(),
        wilor_weights_sha256=hands['weights'],
        v10h_sapiens2={k: old[k] for k in metrics},
        v10h_official_2d={k: new[k] for k in metrics},
        render=dict(path=str(target.relative_to(root)), sha256=sha(target),
                    width=int(drawn.shape[1]), height=int(drawn.shape[0])),
    ))
    print(f'{pair}: wrote {target.name}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('archive', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('stage', choices=('select', 'render'))
    args = parser.parse_args()
    sys.path.insert(0, str(args.out))
    import run_v10h as adapter

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if args.stage == 'select':
        select(args.root, args.out, adapter)
    else:
        render(args.root, args.archive, args.out, adapter)
