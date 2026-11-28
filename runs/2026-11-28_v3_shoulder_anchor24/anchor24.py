"""Head-free single-frame initialization and soft shoulder-midpoint objective."""
from pathlib import Path
import sys

import numpy as np
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT / 'outputs/v3_shoulder_anchor24_20261128'
sys.path.insert(0, str(RUN.parent / '2026-11-28_rw12_head_contour_only'))
from body_only import v3, torso_translation, TorsoOnly
prev = v3.joint.prev
read, write, sha = prev.read, prev.write, prev.sha
SAMPLE = RUN.parent / '2026-11-23_fixed_floor24/evidence/sample.json'
MODES = ('torso_init', 'shoulder_init', 'shoulder_soft')
v3.base.fit.camera_files = prev.ref.camera_files


def shoulder_mid(row, cameras):
    points = {p['name']: p for p in row['points']}
    views = row['inputs']['views']
    assert np.allclose(views['left']['camera']['left_to_view'], np.eye(4))
    T = np.array(views['right']['camera']['left_to_view'])
    rotation = T[:3, :3].T
    origin = -rotation @ T[:3, 3]
    shoulders = []
    for name in ('L_Shoulder', 'R_Shoulder'):
        point = points[name]
        assert all(point['valid'])
        left, right = [cam.camera2world_ray(np.array([xy]))[0] for xy, cam in zip(point['xy'], cameras)]
        right = rotation @ right
        matrix = np.column_stack((left, -right))
        depths, _, rank, _ = np.linalg.lstsq(matrix, origin, rcond=None)
        assert rank == 2 and np.linalg.cond(matrix) < 150 and min(depths) > 0
        shoulders.append((depths[0]*left + origin + depths[1]*right)/2)
    return np.mean(shoulders, axis=0)


def prepare():
    model, camera = prev.ref.common.setup_model()
    layer = model.layer['neutral']
    rest = (layer.J_regressor @ layer.v_template).detach().numpy()
    cams = [camera(p) for p in prev.ref.camera_files()]
    items = []
    receipts = {}
    for split, folder, source_condition in [('test', prev.base.OUT, 'rw20000'), ('validation', prev.VAL, 'baseline')]:
        receipt = read(v3.joint.RUN / f'evidence/{split}_search.json')
        for name in ('prepared', 'protocol'):
            assert sha(folder / f'{name}.json') == receipt[f'{name}_sha256']
        receipts[split] = {name: receipt[f'{name}_sha256'] for name in ('prepared', 'protocol')}
        cfg = read(folder / 'protocol.json')
        if split == 'test':
            template = cfg
        else:
            assert cfg == template
        rows = {r['pair']:r for r in read(folder / 'prepared.json')['items'] if r['condition'] == source_condition}
        for sample in read(SAMPLE)['rows']:
            if sample['split'] != split:
                continue
            raw = rows[sample['pair']]
            row = {k:raw[k] for k in ('pair', 'initial_body_rotation', 'inputs', 'points')}
            seed, reason = prev.base.trial.body_seed(row, cams)
            if reason:
                seed = prev.base.shoulder_hip_recovery(row, cams, rest)
            assert np.allclose(seed, row['initial_body_rotation'])
            center = shoulder_mid(row, cams)
            offsets, count = torso_translation(row, cams, rest)
            for mode in MODES:
                items.append(dict(row, mode=mode, condition='baseline' if mode == MODES[0] else mode,
                                  shoulder_midpoint=center.tolist(), torso_seed=offsets.tolist(), torso_count=count))
    assert len(items) == 72
    cfg.update(head_position_weight=0., shoulder_anchor_sigma_m=.05, shoulder_anchor_weight=.01)
    write(OUT/'protocol.json', cfg)
    write(OUT/'prepared.json', dict(items=items))
    write(RUN/'evidence/inputs.json', dict(archive=receipts, sample_sha256=sha(SAMPLE),
          camera_sha256=[sha(p) for p in prev.ref.camera_files()], prepared_sha256=sha(OUT/'prepared.json'),
          protocol_sha256=sha(OUT/'protocol.json'), conditions=list(MODES),
          shoulder_weight=.01, shoulder_sigma_m=.05, head_weight=0., pairs=len(items)//3))


class ShoulderProblem(TorsoOnly):
    def __init__(self, rows, cfg, model, camera):
        assert cfg['head_position_weight'] == 0 and all('head_position' not in r for r in rows)
        super().__init__([dict(r, head_position=[0.,0.,0.]) for r in rows], cfg, model, camera)
        self.mid = self.t([r['shoulder_midpoint'] for r in self.items])
        self.use_soft = self.t([r['mode'] == 'shoulder_soft' for r in self.items])
        with torch.no_grad():
            body, beta = self.parameters()
            xyz, _ = self.fk(body, beta, self.global0, self.delta, torch.zeros_like(self.tr))
            shoulder_init = self.mid - xyz[:, [16,17]].mean(1)
            torso_init = self.t([r['torso_seed'] for r in self.items])
            mask = self.t([r['mode'] == 'torso_init' for r in self.items]).bool()
            self.tr.copy_(torch.where(mask[:,None], torso_init, shoulder_init))

    def objective(self, values):
        loss, feasible, terms = super().objective(values)
        delta = values[0][:,[16,17]].mean(1) - self.mid
        terms['shoulder_anchor'] = self.cfg['shoulder_anchor_weight'] * self.use_soft * (
            delta / self.cfg['shoulder_anchor_sigma_m']).square().sum(1)
        return loss + terms['shoulder_anchor'], feasible, terms


def guard(event, args):
    if event == 'open' and args and isinstance(args[0], str):
        if Path(args[0]).name in ('reference.json', 'validation_truth.json', 'samples.npz'):
            raise PermissionError('Scoring labels excluded during inference')


if __name__ == '__main__':
    torch.set_num_threads(1)
    sys.addaudithook(guard)
    if sys.argv[1] == 'prepare':
        prepare()
    else:
        assert sys.argv[1] == 'fit'
        v3.base.fit.RUN = v3.base.fit.OUT = OUT
        v3.base.fit.Problem = ShoulderProblem
        sys.argv = [__file__, '--threads', '1']
        v3.base.fit.main()
