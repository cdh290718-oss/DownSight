"""Extend the frozen RoboMoCap stereo pair with the ten official joint projections."""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
from smplx.joint_names import JOINT_NAMES
import torch

from egosmplx_pipeline.io import read, sha, write

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'outputs/robomocap_10h_3s_20261208'
TWELVE = ROOT / 'outputs/robomocap_v10h_official2d_20261209'
SIDES = ('left', 'right')


def signed_fisheye(points, camera):
    """Kannala–Brandt projection using signed optical angle, including z below zero."""
    radius = np.linalg.norm(points[:, :2], axis=1)
    angle = np.arctan2(radius, points[:, 2])
    distortion = np.asarray(camera['official_opencv_fisheye_D']).ravel()
    k = np.asarray(camera['official_opencv_fisheye_K'])
    rho = angle * np.polynomial.polynomial.polyval(angle**2, np.r_[1., distortion])
    xy = points[:, :2] * (rho / radius)[:, None]
    return xy * [k[0, 0], k[1, 1]] + k[:2, 2], angle


def prepare(out):
    sys.path.insert(0, str(out))
    from score_window import JOINTS, references

    window = read(TWELVE / 'window.json')
    pair, = window['pairs']
    key = pair['pair']
    projection = read(TWELVE / 'projection_evidence.json')
    session = ARCHIVE / window['session']
    views, valid, delta, indices, metadata = references(ROOT, session, [pair], list(range(22)))
    assert valid[0] and int(indices[0]) == projection['reference_index']
    assert metadata['reference_model_sha256'] == projection['reference_model_sha256']
    assert np.isclose(delta[0], projection['reference_delta_ms'])
    assert sha(session / 'motions/smplx.npz') == projection['reference_motion_sha256']

    old = read(TWELVE / 'body/input_0.json')
    item, = old['items']
    assert item['pair'] == key
    for path, digest in zip(old['cameras'], (projection['views'][s]['calibration_sha256'] for s in SIDES)):
        assert sha(path) == digest
    pixels, visibility, inspection = [], [], {}
    names = JOINT_NAMES[:22]
    assert names[15] == 'head' and set(JOINTS.values()) <= set(range(len(names)))
    for view, side, camera_path in zip(views, SIDES, old['cameras']):
        points = view[0]
        camera = read(camera_path)
        xy, angles = signed_fisheye(points, camera)
        positive = points[:, 2] > 0
        projected, _ = cv2.fisheye.projectPoints(
            points[positive].reshape(-1, 1, 3).copy(), np.zeros(3), np.zeros(3),
            np.asarray(camera['official_opencv_fisheye_K']),
            np.asarray(camera['official_opencv_fisheye_D']),
        )
        np.testing.assert_allclose(xy[positive], projected.reshape(-1, 2), atol=1e-7, rtol=0)
        in_frame = ((xy >= 0) & (xy < camera['size'])).all(axis=1)
        standard = in_frame & positive
        assert np.flatnonzero(~standard).tolist() == [15]
        assert not positive[15] and not in_frame[15] and angles[15] < 1.8
        pixels.append(xy)
        visibility.append(standard)
        inspection[side] = dict(
            observed_inside=int(standard.sum()), synthetic_head=True,
            head_z_mm=float(points[15, 2] * 1000),
            head_angle_from_optical_axis_deg=float(np.rad2deg(angles[15])),
            original_camera_sha256=sha(camera_path),
        )
    for point in item['points']:
        j = JOINTS[point['name']]
        np.testing.assert_allclose(point['xy'], [uv[j] for uv in pixels], atol=1e-3, rtol=0)
        assert point['valid'] == [bool(mask[j]) for mask in visibility]
    extra = [j for j in range(22) if j not in JOINTS.values()]
    item['points'].extend(dict(name=names[j], native_index=j, xy=[uv[j].tolist() for uv in pixels],
                               valid=[True, True]) for j in extra)

    (out / 'images').mkdir()
    (out / 'actions').symlink_to(ARCHIVE / 'actions', target_is_directory=True)
    images, cameras = [], []
    for side, source in zip(SIDES, item['images']):
        image = out / 'images' / f'{key}_{side}.png'
        image.symlink_to(Path(source).resolve())
        cam = out / f'camera_{side}.json'
        cam.symlink_to(ARCHIVE / cam.name)
        images.append(image)
        cameras.append(cam)
    item['images'] = list(map(str, images))
    inputs = out / 'body/input_0.json'
    write(inputs, dict(items=[item], cameras=list(map(str, cameras))))
    write(out / 'window.json', window)
    write(out / 'evidence/inputs.json', dict(
        cases={key: dict(paths=list(map(str, images)), images=list(map(sha, images)))},
        cameras=list(map(sha, cameras)), joint_names=projection['joint_names'], shards=1,
        seed_failures={}, detection_sha256=None,
    ))
    write(out / 'verification.json', dict(revision='ff22a2967bbf483bbda9a330e696de1264cb85dc'))
    write(out / 'projection_evidence.json', dict(
        projection, official_joint_names=names, extra_joint_names=[names[j] for j in extra],
        observations=inspection, body_input_sha256=sha(inputs),
    ))
    print(f'{key}: 22 joints per eye, with one synthetic outside-frame head observation per view', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    prepare(args.out.resolve())
