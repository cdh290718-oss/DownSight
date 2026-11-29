"""Run the original D v3 body solver with bilateral shoulder-derived Head."""
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
REFERENCE = RUN.parent / '2026-11-25_realvideo4_dv3'
sys.path.insert(0, str(REFERENCE))
from solve import SIDES, cameras, read, sha, v3, write

OUT = ROOT / 'outputs/video003_midshoulder_native_wilor_20261129'
FRAME_SOURCE = RUN.parent/'2026-11-27_video003_strict_v5/evidence/frames.json'
DETECTION_SOURCE = RUN.parent/'2026-11-27_video34_uniform_v5/evidence/detection.json'
ARCHIVE = ROOT/'outputs/video34_uniform_v5_20261127'


def triangulate(point, cam, transform):
    xy = np.array(point['xy'])
    assert xy.shape == (2, 2) and np.isfinite(xy).all() and all(point['valid'])
    left, right = [eye.camera2world_ray(uv[None])[0] for eye, uv in zip(cam, xy)]
    inv_rotation = transform[:3, :3].T
    center = -inv_rotation @ transform[:3, 3]
    right = inv_rotation @ right
    matrix = np.column_stack((left, -right))
    depths, _, rank, _ = np.linalg.lstsq(matrix, center, rcond=None)
    condition = float(np.linalg.cond(matrix))
    assert rank == 2 and condition < 150 and min(depths) > 0, (point['name'], depths, condition)
    a, b = depths[0] * left, center + depths[1] * right
    return (a + b) / 2, dict(name=point['name'], xy=xy.tolist(), in_image=point['valid'],
                             depth_m=depths.tolist(), ray_gap_mm=float(np.linalg.norm(a-b)*1000),
                             condition=condition)


def prepare():
    method = read(ROOT/'configs/golden_d.2d-v3.json')
    assert all(sha(ROOT / f['path']) == f['sha256'] for f in method['locked_files'])
    calib = read(REFERENCE/'evidence/calibration.json')
    assert [sha(p) for p in cameras()] == calib['converted']
    protocol = v3.base.OUT/'protocol.json'
    reference = read(v3.base.RUN/'evidence/inputs.json')
    assert sha(protocol) == reference['protocol_sha256']
    proto_file = v3.base.OUT/'prepared.json'
    assert sha(proto_file) == reference['solver_input_sha256']
    template = read(proto_file)['items'][0]['points']
    mapping = v3.prev.mapping()
    det_file = ARCHIVE/'predictions.json'
    detection = read(DETECTION_SOURCE)
    assert sha(det_file) == detection['predictions_sha256']
    detections = read(det_file)
    model, camera = v3.ref.common.setup_model()
    cams = [camera(path) for path in cameras()]
    layer = model.layer['neutral']
    rest = (layer.J_regressor @ layer.v_template).detach().numpy()
    offset = rest[15] - rest[[16,17]].mean(0)
    frames = read(FRAME_SOURCE)
    assert [f['pair'] for f in frames] == [f'v003_{i:02d}' for i in range(1,11)]
    transform = np.asarray(calib['T'])
    views = {s:dict(camera=dict(left_to_view=t)) for s,t in
             zip(SIDES,(np.eye(4).tolist(),calib['T']))}
    receipts, rows = {}, []
    for frame in frames:
        key = frame['pair']
        preds = []
        for eye in SIDES:
            image = ARCHIVE/'images'/f'{key}_{eye}.png'
            pred = detections[image.name]
            assert sha(image) == frame['views'][eye]['frame'] == pred['image_sha256']
            preds.append(pred['xy'])
            link = OUT/'images'/image.name
            if not link.exists():
                link.symlink_to(image)
            assert sha(link) == pred['image_sha256']
        points = []
        for p, channel in zip(template,mapping):
            xy = np.array([det[channel] for det in preds])
            valid = ((xy >= 0) & (xy < [1280,720])).all(axis=1)
            fields = ('name','index','native_index','group')
            points.append(dict({k:p[k] for k in fields}, accepted=False, xy=xy.tolist(),
                               valid=valid.tolist()))
        row = dict(pair=key, condition='baseline', inputs=dict(views=views), points=points)
        seed, reason = v3.base.trial.body_seed(row,cams)
        if reason:
            seed = v3.base.shoulder_hip_recovery(row,cams,rest)
        row['initial_body_rotation'] = seed.tolist()
        points = {p['name']:p for p in points}
        shoulders = [triangulate(points[name], cams, transform)
                     for name in ('L_Shoulder', 'R_Shoulder')]
        center = np.mean([xyz for xyz, _ in shoulders], axis=0)
        head = center + np.asarray(row['initial_body_rotation']) @ offset
        row['head_position'] = head.tolist()
        details = [receipt for _,receipt in shoulders]
        rows.append(row)
        receipts[key] = dict(relative_s=frame['relative_s'], seed_fallback=reason, shoulders=details, stereo_shoulders_in_image=all(all(d['in_image']) for d in details),
                             midpoint_m=center.tolist(), head_m=head.tolist(),
                             valid_joint_views=sum(sum(p['valid']) for p in row['points']),
                             images=[frame['views'][s]['frame'] for s in SIDES])
    assert len(receipts) == len(rows) == len(frames) == 10
    folder = v3.shard(0)
    write(folder/'prepared.json', dict(items=rows))
    shutil.copyfile(protocol, folder/'protocol.json')
    write(RUN/'evidence/inputs.json', dict(shards={'0':sha(folder/'prepared.json')},
          frame_manifest_sha256=sha(FRAME_SOURCE), detection_sha256=sha(det_file),
          detection_weights_sha256=detection['weights_sha256'], protocol_sha256=sha(protocol),
          cameras=calib['converted'], template_offset_m=offset.tolist(), cases=receipts, exit_status=0))
    for key, receipt in receipts.items():
        print(key, receipt['stereo_shoulders_in_image'], receipt['head_m'],
              [round(p['ray_gap_mm'], 1) for p in receipt['shoulders']], flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    v3.RUN, v3.OUT, v3.FIT = RUN, OUT, OUT/'fit'
    v3.ref.camera_files = cameras
    job = sys.argv[1]
    if job == 'prepare':
        prepare()
    else:
        receipts = read(RUN/'evidence/inputs.json')
        assert sha(v3.shard(0)/'prepared.json') == receipts['shards']['0']
        assert sha(v3.shard(0)/'protocol.json') == receipts['protocol_sha256']
        sys.addaudithook(v3.base.fit.forbid_gt)
        {'body':v3.fit, 'candidates':v3.candidates}[job](0)
