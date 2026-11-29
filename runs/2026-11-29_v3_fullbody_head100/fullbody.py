"""Infer Head without a Head penalty, then use it as an ordinary v3 input."""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch.nn import functional as F

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT/'outputs/v3_fullbody_head100_20261129'
sys.path.insert(0, str(RUN.parent/'2026-11-29_v3_midshoulder_head100'))
import midshoulder as previous

prev, solver = previous.prev, previous.solver
read, sha, write = previous.read, previous.sha, previous.write
SHARDS, TRUTH = previous.SHARDS, previous.TRUTH
MODES = ('auto_all', 'official_all')
BODY_SIGMA_M = .02
TorsoOnly = prev.base.trial.TorsoOnly


class BodyOnly(TorsoOnly):
    def __init__(self, rows, cfg, model, camera):
        super().__init__(rows, cfg, model, camera)
        self.official = self.t([r['mode'] == 'official_all' for r in rows]).bool()
        self.group_masks_3d = {group:self.t([p["group"]==group for p in self.items[0]["points"]])
                               for group in self.group_ids}
        self.xyz_target = self.t([[p.get('target_3d', [0.,0.,0.]) for p in r['points']] for r in rows])

    def objective(self, values):
        loss, feasible, terms = super().objective(values)
        if self.official.any():
            joints = values[0][:,self.native_ids]
            distances = (joints-self.xyz_target).norm(dim=-1)/BODY_SIGMA_M
            costs = F.huber_loss(distances, torch.zeros_like(distances),
                                 delta=self.cfg['metric_huber_delta'], reduction='none')
            for group, mask in self.group_masks_3d.items():
                key = 'metric/'+group
                weight = self.cfg['shoulder_weight'] if group == 'shoulder' else 1.
                replacement = self.cfg['metric_loss_weight']*weight*(costs*mask).sum(1)/mask.sum().clamp_min(1)
                loss = loss + torch.where(self.official, replacement-terms[key], 0.)
                terms[key] = torch.where(self.official, replacement, terms[key])
        return loss, feasible, terms


def get_folder(index, phase):
    return OUT / str(index) / phase


def prepare():
    model, camera = prev.ref.common.setup_model()
    cameras = [camera(p) for p in prev.ref.camera_files()]
    rec = read(previous.RUN/'evidence/inputs.json')
    assert sha(TRUTH)==rec['truth']
    truth = read(TRUTH)
    receipts = []
    for index in range(SHARDS):
        archive = previous.checked_folder(index)
        folder = get_folder(index, 'body_only')
        folder.mkdir(parents=True, exist_ok=True)
        config = read(archive/'protocol.json')
        config.update(head_position_weight=0., head_rotation_weight=0.)
        rows = []
        for row in read(archive/'prepared.json')['items']:
            if row['mode'] == 'stereo_mid':
                rows.append(dict(row, mode='auto_all'))
            elif row['mode'] == 'official_mid':
                points = []
                for pt in row['points']:
                    xyz = np.array(truth[row['pair']]['gt'][prev.ref.common.NATIVE_IDS.index(pt['native_index'])])
                    reprojected, valid = [], []
                    for view, (eye, cam) in enumerate(zip(('left','right'), cameras)):
                        transform = np.array(row['inputs']['views'][eye]['camera']['left_to_view'])
                        viewed = transform[:3,:3] @ xyz + transform[:3,3]
                        use_projection = pt['valid'][view] and viewed[2] > 0
                        valid.append(bool(use_projection))
                        uv = cam.world2camera(viewed[None])[0].tolist() if use_projection else pt['xy'][view]
                        reprojected.append(uv)
                    assert np.isfinite(reprojected).all()
                    points.append(dict(pt, xy=reprojected, valid=valid, target_3d=xyz.tolist()))
                rows.append(dict(row, mode='official_all', points=points))
        write(folder/'prepared.json',dict(items=rows))
        write(folder/'protocol.json',config)
        receipts.append(dict(prepared=sha(folder/'prepared.json'),protocol=sha(folder/'protocol.json')))
    write(RUN/'evidence/inputs.json',dict(shards=receipts, manifest=rec['manifest'],
          truth=rec['truth'], camera=rec['cameras'], body_sigma_m=BODY_SIGMA_M,
          pair_count=100, modes=MODES,exit_status=0))


def fit_and_select(folder, problem):
    fit = prev.base.fit
    fit.RUN = fit.OUT = folder
    fit.Problem = problem
    sys.argv = [__file__, '--threads', '1']
    fit.main()
    prev.base.trial.TorsoOnly = problem
    previous.select(folder)
    prev.base.trial.TorsoOnly = TorsoOnly


def reinject(index, folder):
    model,_ = prev.ref.common.setup_model()
    layer = model.layer['neutral']
    archive = previous.checked_folder(index)
    rows = {r['pair']:r for r in read(archive/'prepared.json')['items'] if r['mode']=='stereo_mid'}
    selection = read(folder/'selection.json')
    assert sha(folder/'selected.npz') == selection['selected_sha256']
    with np.load(folder/'selected.npz') as saved:
        poses = dict(saved)
    selected = []
    for r in selection['rows']:
        if r['status'] != 'ok':
            continue
        pair, mode = r['pair'], r['mode']
        full = prev.ref.full_joints(poses,layer,r['index'])
        selected.append(dict(rows[pair],mode=mode,head_position=full[15].tolist(),
                             condition='baseline' if mode=='official_all' else mode))
    # For each pair the solver requires one row tagged baseline to build the fixed shape basis.
    baselines = {r['pair'] for r in selected if r['condition']=='baseline'}
    for row in selected:
        if row['pair'] not in baselines:
            row['condition'] = 'baseline'
    destination = get_folder(index,'reinject')
    destination.mkdir(exist_ok=True)
    write(destination/'prepared.json',dict(items=selected))
    write(destination/'protocol.json',read(archive/'protocol.json'))
    fit_and_select(destination,TorsoOnly)


def exclude_truth(event,args):
    if event=='open' and args and isinstance(args[0],str) and Path(args[0]).name==TRUTH.name:
        raise PermissionError('Official Head reference is unavailable to the optimizer')


if __name__ == '__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1]=='prepare':
        prepare()
    else:
        index = int(sys.argv[2])
        sys.addaudithook(exclude_truth)
        folder = get_folder(index,'body_only')
        rec = read(RUN/'evidence/inputs.json')['shards'][index]
        assert all(sha(folder/f'{name}.json')==digest for name,digest in rec.items())
        fit_and_select(folder,BodyOnly)
        reinject(index,folder)
