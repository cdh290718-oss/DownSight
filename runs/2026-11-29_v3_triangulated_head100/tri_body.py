"""Estimate Head by fitting the v3 skeleton to automatic stereo 3D keypoints."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch.nn import functional as F

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT/'outputs/v3_triangulated_head100_20261129'
sys.path.insert(0, str(RUN.parent/'2026-11-29_v3_fullbody_head100'))
from fullbody import BODY_SIGMA_M, SHARDS, TRUTH, TorsoOnly, exclude_truth, fit_and_select, prev, previous, read, sha, write

geo_path = RUN.parent/'2026-11-04_session-hand6-v2/code/prepare.py'
spec = spec_from_file_location('archived_stereo_geometry', geo_path)
geo = module_from_spec(spec)
spec.loader.exec_module(geo)

MODES = ('raw_stereo', 'weighted_stereo')


def triangulate(cams, transform, point):
    if not all(point['valid']):
        return None, None
    rotation, offset = transform[:3,:3], transform[:3,3]
    left, right = [c.camera2world_ray(np.asarray([xy],float))[0] for c,xy in zip(cams,point['xy'])]
    right = rotation.T @ right
    origin = -rotation.T @ offset
    rays = np.column_stack((left, -right))
    depth, _, rank, _ = np.linalg.lstsq(rays,origin,rcond=None)
    raw = (left*depth[0]+origin+right*depth[1])/2
    if rank < 2 or np.min(depth)<=0 or not np.isfinite(raw).all():
        raw = None
    return raw, geo.triangulate(cams,rotation,offset,np.asarray(point['xy']))


class TriangulatedBody(TorsoOnly):
    def __init__(self, rows, cfg, model, camera):
        super().__init__(rows, cfg, model, camera)
        self.measured = self.t([[p['used_3d'] for p in row['points']] for row in self.items])
        self.targets = self.t([[p['target_3d'] for p in row['points']] for row in self.items])
        self.whitening = self.t([[p['whitening'] for p in row['points']] for row in self.items])
        self.groups = {group:self.t([p['group']==group for p in self.items[0]['points']])
                       for group in self.group_ids}

    def objective(self, values):
        _, feasible, terms = super().objective(values)
        residual = values[0][:,self.native_ids]-self.targets
        normalized = torch.einsum('bnij,bnj->bni',self.whitening,residual).norm(dim=-1)
        costs = F.huber_loss(normalized,torch.zeros_like(normalized),
                             delta=self.cfg['metric_huber_delta'],reduction='none')
        for group, member in self.groups.items():
            mask = self.measured*member
            multiplier = self.cfg['shoulder_weight'] if group=='shoulder' else 1.
            terms['metric/'+group] = (self.cfg['metric_loss_weight']*multiplier*
                                      (costs*mask).sum(1)/mask.sum(1).clamp_min(1))
        return sum(terms.values()), feasible, terms


def prepare():
    _,camera = prev.ref.common.setup_model()
    cams = [camera(p) for p in prev.ref.camera_files()]
    receipt = read(previous.RUN/'evidence/inputs.json')
    assert [sha(p) for p in prev.ref.camera_files()]==receipt['cameras']
    raw_whitening = np.eye(3)/BODY_SIGMA_M
    checks, masks = [], []
    for index in range(SHARDS):
        original = previous.checked_folder(index)
        folder = OUT/str(index)
        folder.mkdir(exist_ok=True,parents=True)
        cfg = dict(read(original/'protocol.json'),head_position_weight=0.,head_rotation_weight=0.)
        rows = []
        for row in read(original/'prepared.json')['items']:
            if row['mode']!='stereo_mid':
                continue
            transform = np.asarray(row['inputs']['views']['right']['camera']['left_to_view'])
            assert np.allclose(row['inputs']['views']['left']['camera']['left_to_view'],np.eye(4))
            by_mode = {mode:[] for mode in MODES}
            for point in row['points']:
                raw, refined = triangulate(cams,transform,point)
                weighted = refined is not None and refined['accepted']
                observations = [(raw is not None, raw, raw_whitening),
                                (weighted, refined['point_cam3_m'] if weighted else None,
                                 np.asarray(refined['whiten_cam3'])/np.sqrt(3) if weighted else raw_whitening)]
                for mode,(used,xyz,whitening) in zip(MODES,observations):
                    by_mode[mode].append(dict(point, used_3d=used,
                                              target_3d=np.asarray(xyz).tolist() if used else [0.,0.,0.],
                                              whitening=whitening.tolist()))
                masks.append(dict(pair=row['pair'],joint=point['name'],raw=raw is not None,weighted=weighted,
                                  geometric_status=refined['reason'] if refined else 'missing_view'))
            for mode in MODES:
                assert sum(p['used_3d'] for p in by_mode[mode])>=2
                rows.append(dict(row,points=by_mode[mode],mode=mode,
                                 condition='baseline' if mode=='raw_stereo' else mode))
        write(folder/'protocol.json',cfg)
        write(folder/'prepared.json',dict(items=rows))
        checks.append(dict(protocol=sha(folder/'protocol.json'),prepared=sha(folder/'prepared.json')))
    assert len(masks)==1200
    write(RUN/'evidence/inputs.json',dict(shards=checks,geometry_sha256=sha(geo_path),
         reference_preparation_sha256=sha(previous.RUN/'evidence/inputs.json'),
         raw_huber_scale_m=BODY_SIGMA_M,cameras=receipt['cameras'],
         manifest=receipt['manifest'],truth=receipt['truth'],modes=MODES,exit_status=0))
    write(RUN/'evidence/point_coverage.json',dict(points=masks,exit_status=0))


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    sys.addaudithook(exclude_truth)
    if sys.argv[1]=='prepare':
        prepare()
    else:
        index = int(sys.argv[2])
        folder = OUT/str(index)
        record = read(RUN/'evidence/inputs.json')['shards'][index]
        assert all(sha(folder/f'{name}.json')==digest for name,digest in record.items())
        fit_and_select(folder,TriangulatedBody)
