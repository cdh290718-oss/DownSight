"""Create a single v10h input pair from official 3D-to-2D fish-eye projections."""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from egosmplx_pipeline.io import read, sha, write


def prepare(root, archive, out, baseline):
    sys.path.insert(0, str(out))
    from run_v10h import load
    from score_window import JOINTS, SIDES, references

    v7 = load('projection_v7_mapping', root / 'runs/2026-11-29_golden_d_v7/method.py')
    common = v7.prev.ref.common
    names = [common.NAMES[i] for i in common.OBS]
    native_ids = v7.prev.mapping()
    assert len(names) == len(native_ids) == len(JOINTS) == 12
    assert [common.NATIVE_IDS[i] for i in common.OBS] == [JOINTS[name] for name in names]
    window = read(archive / 'window.json')
    pair = next(row for row in window['pairs'] if row['left_frame'] == 216)
    key = pair['pair']
    prior = read(archive / 'comparison.json')
    old = next(row for row in prior['rows'] if row['frame'] == pair['left_frame'])
    assert names == prior['joint_names']

    session = archive / window['session']
    views, valid, delta, indices, model_info = references(
        root, session, [pair], [JOINTS[name] for name in names],
    )
    assert valid[0] and int(indices[0]) == old['reference_index']
    assert np.isclose(delta[0], old['reference_delta_ms'])
    assert model_info['reference_model_sha256'] == prior['summary']['reference_model_sha256']
    assert np.allclose(views[0][0] @ np.asarray(pair['left_to_right'])[:3, :3].T
                       + np.asarray(pair['left_to_right'])[:3, 3], views[1][0], atol=1e-7)

    (out / 'images').mkdir()
    (out / 'actions').symlink_to(archive / 'actions', target_is_directory=True)
    old_inputs = read(archive / 'evidence/inputs.json')
    observations, observed = [], {}
    for view, side in zip(views, SIDES):
        image = archive / 'images' / f'{key}_{side}.png'
        image_sha = sha(image)
        assert image_sha == old_inputs['cases'][key]['images'][SIDES.index(side)]
        (out / 'images' / image.name).symlink_to(image)
        calib = archive / f'camera_{side}.json'
        (out / calib.name).symlink_to(calib)
        camera = read(calib)
        xyz = view[0]
        xy, _ = cv2.fisheye.projectPoints(
            xyz.reshape(-1, 1, 3).copy(), np.zeros(3), np.zeros(3),
            np.asarray(camera['official_opencv_fisheye_K']),
            np.asarray(camera['official_opencv_fisheye_D']),
        )
        xy = xy.reshape(-1, 2)
        assert np.isfinite(xy).all() and (xyz[:, 2] > 0).all()
        inside = ((xy >= 0) & (xy < camera['size'])).all(axis=1)
        assert inside.all(), (side, [name for name, keep in zip(names, inside) if not keep])
        observations.append(dict(image_sha256=image_sha, xy=xy.tolist()))
        observed[side] = dict(image_sha256=image_sha, calibration_sha256=sha(calib),
                              in_frame=int(inside.sum()))
    assert [observed[side]['calibration_sha256'] for side in SIDES] == old_inputs['cameras']
    write(out / 'window.json', dict(session=window['session'], pairs=[pair]))
    points = out / 'detections.json'
    write(points, dict(source='official_smplx_projection', native_ids=native_ids,
                       weights_sha256=None, observations={key: observations}))
    write(out / 'verification.json', dict(revision=baseline))
    write(out / 'projection_evidence.json', dict(
        pair=key, session=window['session'], dataset_time_s=pair['t_s'],
        clip_time_s=pair['t_s'] - window['pairs'][0]['t_s'],
        frames=[pair[side + '_frame'] for side in SIDES],
        stereo_delta_ms=pair['stereo_delta_ms'], reference_index=int(indices[0]),
        reference_delta_ms=float(delta[0]), joint_names=names, views=observed,
        reference_motion_sha256=sha(session / 'motions/smplx.npz'),
        reference_camera_poses_sha256=sha(session / 'cameras/poses.npz'),
        projection_file_sha256=sha(points), **model_info,
    ))
    print(f'{key}: projected {len(names)} official points into each view', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('archive', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('baseline')
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    prepare(args.root, args.archive, args.out, args.baseline)
