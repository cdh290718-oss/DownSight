"""Keep stereo-derived torso directions as soft constraints during v3 fitting."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT/'outputs/rw100_v3_torso_direction_20261129'
sys.path.insert(0, str(RUN.parent/'2026-11-29_v3_fullbody_head100'))
from fullbody import SHARDS, TorsoOnly, exclude_truth, fit_and_select, prev, previous, read, sha, write

geo_path = RUN.parent/'2026-11-04_session-hand6-v2/code/prepare.py'
spec = spec_from_file_location('stereo_geometry', geo_path)
geo = module_from_spec(spec)
spec.loader.exec_module(geo)
POINTS = ('L_Shoulder','R_Shoulder','L_Hip','R_Hip')
AXES = ('pelvis_lateral','torso_up','shoulder_lateral')
WEIGHTS = (.0005,.001,.00025)
DIRECTION_SCALE_DEG = 15.


def directions(points):
    left_shoulder, right_shoulder, left_hip, right_hip = points.unbind(-2)
    vectors = torch.stack((left_hip-right_hip,
                           (left_shoulder+right_shoulder-left_hip-right_hip)/2,
                           left_shoulder-right_shoulder), dim=-2)
    return F.normalize(vectors, dim=-1)


class DirectionProblem(TorsoOnly):
    def __init__(self, rows, cfg, model, camera):
        super().__init__(rows, cfg, model, camera)
        self.targets = self.t([r['directions'] for r in self.items])
        self.axis_weight = self.t([r['direction_valid'] for r in self.items]) * self.t(cfg['direction_weights'])
        self.direction_scale = 2*np.sin(np.deg2rad(cfg['direction_scale_deg'])/2)

    def objective(self, values):
        loss, feasible, terms = super().objective(values)
        axes = directions(values[0][:,[16,17,1,2]])
        costs = ((axes-self.targets)/self.direction_scale).square().sum(-1)*.5
        terms['torso_direction'] = (costs*self.axis_weight).sum(-1)
        return loss+terms['torso_direction'], feasible, terms


def prepare():
    _, camera = prev.ref.common.setup_model()
    cameras = [camera(p) for p in prev.ref.camera_files()]
    previous_receipt = read(previous.RUN/'evidence/inputs.json')
    assert [sha(p) for p in prev.ref.camera_files()]==previous_receipt['cameras']
    shards, validity = [], []
    for index in range(SHARDS):
        source = previous.checked_folder(index)
        destination = OUT/str(index)
        destination.mkdir(parents=True,exist_ok=True)
        cfg = read(source/'protocol.json')
        cfg.update(direction_weights=WEIGHTS,direction_scale_deg=DIRECTION_SCALE_DEG)
        rows = []
        for row in read(source/'prepared.json')['items']:
            if row['mode']!='stereo_mid':
                continue
            transform = np.asarray(row['inputs']['views']['right']['camera']['left_to_view'])
            assert np.allclose(row['inputs']['views']['left']['camera']['left_to_view'],np.eye(4))
            points = {p['name']:p for p in row['points']}
            geometry = {}
            for name in POINTS:
                point = points[name]
                if all(point['valid']):
                    geometry[name] = geo.triangulate(cameras,transform[:3,:3],transform[:3,3],np.asarray(point['xy']))
            good = {n: n in geometry and geometry[n]['accepted'] for n in POINTS}
            xyz = np.array([previous.solver.stereo_joint(row,n,cameras) if good[n] else np.zeros(3) for n in POINTS])
            valid = (good['L_Hip'] and good['R_Hip'],all(good.values()),good['L_Shoulder'] and good['R_Shoulder'])
            axis = directions(torch.from_numpy(xyz)).numpy()
            valid = [bool(ok and np.linalg.norm(d)>.99) for d,ok in zip(axis,valid)]
            rows.append(dict(row,mode='direction',condition='baseline',
                             directions=axis.tolist(),direction_valid=valid))
            validity.append(dict(pair=row['pair'],points=good,directions=dict(zip(AXES,valid))))
        write(destination/'prepared.json',dict(items=rows))
        write(destination/'protocol.json',cfg)
        shards.append(dict(prepared=sha(destination/'prepared.json'),protocol=sha(destination/'protocol.json')))
    assert len(validity)==100
    write(RUN/'evidence/inputs.json',dict(shards=shards,weights=dict(zip(AXES,WEIGHTS)),
          direction_scale_deg=DIRECTION_SCALE_DEG, geometry_sha256=sha(geo_path),
          previous_input_sha256=sha(previous.RUN/'evidence/inputs.json'),
          manifest=previous_receipt['manifest'],truth=previous_receipt['truth'],
          camera_sha256=previous_receipt['cameras'],validity=validity,exit_status=0))


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    sys.addaudithook(exclude_truth)
    if sys.argv[1]=='prepare':
        prepare()
    else:
        index = int(sys.argv[2])
        folder = OUT/str(index)
        hashes = read(RUN/'evidence/inputs.json')['shards'][index]
        assert all(sha(folder/f'{name}.json')==digest for name,digest in hashes.items())
        fit_and_select(folder, DirectionProblem)
