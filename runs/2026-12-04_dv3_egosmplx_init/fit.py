"""Fit a calibrated DV3 stereo pair using a completed left-eye EgoSMPLX prediction."""
import argparse
from copy import copy
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from egosmplx_pipeline.body_common import BODY_POSE_NAMES
from egosmplx_pipeline.io import read, sha, write

ROOT = Path(__file__).resolve().parents[2]
V7_PATH = ROOT / 'runs/2026-11-29_golden_d_v7/method.py'
SPEC = importlib.util.spec_from_file_location('golden_d_v7', V7_PATH)
v7 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v7)
original = v7.prev.base.trial.TorsoOnly


class NetworkInitialization(original):
    def __init__(self, rows, cfg, model, camera):
        super().__init__(rows, cfg, model, camera)
        self.fixed_betas = self.t([item['ego_betas'] for item in self.items])
        with torch.no_grad():
            pose = self.t([item['ego_body_pose'] for item in self.items])
            active = (pose * self.mask)[:, self.body_ids]
            norms = active.norm(dim=-1).clamp_min(1e-8)
            self.bodyvar.copy_(active * (self.caps / norms).clamp_max(1.)[..., None])
            error = self.head_pos - self.forward()[0][:, 15]
            self.tr.add_(error)
            head_error = (self.forward()[0][:, 15] - self.head_pos).norm(dim=-1)
        self.initialization = {
            item['pair']: dict(self.initialization[item['pair']],
                               clipped_joints=[BODY_POSE_NAMES[j] for j, clipped in zip(self.body_ids.tolist(), over) if clipped],
                               head_alignment_error_m=err, betas=self.fixed_betas[i].tolist())
            for i, (item, over, err) in enumerate(zip(self.items, (norms > self.caps).tolist(), head_error.tolist()))
        }

    def parameters(self):
        pose, delta_betas = super().parameters()
        return pose, self.fixed_betas + delta_betas


class PositiveDepthStart(NetworkInitialization):
    def __init__(self, rows, cfg, model, camera):
        super().__init__(rows, cfg, model, camera)
        with torch.no_grad():
            xyz = self.forward()[0][:, self.native_ids]
            minimum = max(0.01, cfg['minimum_observed_joint_z_m'])
            for i, item in enumerate(self.items):
                transforms = self.transforms[i, :, 2]
                if not (transforms[:, 2] > 0).all() or not self.selected[i].any():
                    raise ValueError(f"{item['pair']}: cannot establish positive depth along the left camera Z axis")
                depths = transforms[:, :3] @ xyz[i, self.selected[i]].T + transforms[:, 3, None]
                shift = ((minimum - depths.min(dim=1).values) / transforms[:, 2]).max().clamp_min(0.)
                self.tr[i, 2] += shift
                self.initialization[item['pair']]['depth_start_shift_m'] = shift.item()
            assert self.objective(self.forward())[1].all()


def prediction_parameters(path):
    with np.load(path, allow_pickle=False) as prediction:
        params = {}
        for name, shape in [('body_pose', (21, 3)), ('betas', (10,))]:
            if name not in prediction:
                raise ValueError(f'{path.name}: missing {name}')
            value = np.asarray(prediction[name], dtype=np.float32)
            if value.shape not in (shape, (1, int(np.prod(shape))), (int(np.prod(shape)),)) or not np.isfinite(value).all():
                raise ValueError(f'{path.name}: invalid {name} shape or nonfinite values')
            params[name] = value.reshape(shape)
    return params


def select(rows, output, model, camera, cameras, images, cfg):
    """Reuse the archived zero-beta searches on each prediction's shaped template."""
    completion = read(output / 'fit_complete.json')
    assert completion['steps'] == 20000 and completion['exit_status'] == 0
    assert completion['ids'] == [[row['pair'], 'baseline', '2d'] for row in rows]
    with np.load(output / 'budget_20000.npz', allow_pickle=False) as archive:
        fitted = dict(archive)
    adapters = [read(path)['input_adapter'] for path in cameras]
    neutral = model.layer['neutral']
    chosen, results = [], []
    with torch.no_grad():
        for i, row in enumerate(rows):
            pair = row['pair']
            step = int(fitted['selected_step'][i])
            betas = fitted['betas'][i:i+1]
            assert np.array_equal(betas[0], np.asarray(row['ego_betas'], dtype=np.float32))
            if step < 0:
                results.append(dict(pair=pair, status='no feasible checkpoint', checkpoint=step))
                continue

            # Only the rest mesh changes. Keep the original model available for export and scoring.
            layer = copy(neutral)
            displacement = torch.einsum('vck,k->vc', neutral.shapedirs[:, :, :10], torch.from_numpy(betas[0]))
            layer._buffers = dict(neutral._buffers, v_template=neutral.v_template + displacement)
            shaped_model = SimpleNamespace(layer={'neutral': layer}, joint_idx=model.joint_idx)
            # The shape penalty is constant within this pair. Add it back to the final score.
            penalty = (cfg['shape_prior_weight'] * torch.from_numpy(betas).square().mean()).item()
            pack = {name: value[i:i+1].copy() for name, value in fitted.items()}
            pack['betas'].fill(0)
            pack['loss'] -= penalty
            body = {name: pack[name][0] for name in v7.search.FIELDS}
            seed = {name: value.copy() for name, value in body.items()}
            wrists = v7.wrist.frame_candidates(row, pack, 0, shaped_model, camera, images[pair], adapters, cfg)
            for (shoulder, elbow, _), candidates in zip(v7.wrist.ARMS, wrists):
                seed['body_pose'][[shoulder - 1, elbow - 1]] = min(candidates, key=lambda result: result['loss'])['pose']
            candidates, probes = v7.search.frame(row, seed, body, shaped_model, camera, cfg)
            difference = abs(candidates[0]['loss'] + penalty - float(fitted['loss'][i]))
            assert difference < 2e-6, (pair, difference)
            best = min(candidates, key=lambda result: result['loss'])
            results.append(dict(pair=pair, status='ok', index=len(chosen), choice=best['name'], checkpoint=step,
                                loss=best['loss'] + penalty, adam_loss=float(fitted['loss'][i]),
                                adam_rescore_abs_difference=difference, probes=probes))
            chosen.append({**body, **{name: best[name] for name in v7.search.FIELDS[:3]}, 'betas': betas[0]})
    if chosen:
        with (output / 'selected.npz').open('xb') as handle:
            np.savez_compressed(handle, **{name: np.stack([item[name] for item in chosen]) for name in v7.search.FIELDS})
    return results


def run(inputs, output, positive_depth_start=False):
    data = read(inputs)
    items = data['items']
    ids = [item['dv3']['pair'] for item in items]
    if not ids or len(set(ids)) != len(ids) or len(data['cameras']) != 2:
        raise ValueError('Expected unique stereo pairs and two cameras ordered left, right')
    cameras = [inputs.parent / path for path in data['cameras']]
    rows, inputs_by_pair, images = [], {}, {}
    for item, pair in zip(items, ids):
        row, pred = item['dv3'], item['prediction']
        if len(item['images']) != 2:
            raise ValueError(f'{pair}: expected two images ordered left, right')
        image_paths = [inputs.parent / path for path in item['images']]
        image_hashes = [sha(path) for path in image_paths]
        prediction = inputs.parent / pred['file']
        if image_hashes[0] != pred['image_sha256'] or sha(prediction) != pred['sha256']:
            raise ValueError(f'{pair}: EgoSMPLX prediction or its left image does not match the recorded digest')
        images[pair] = [cv2.imread(str(path)) for path in image_paths]
        if any(image is None for image in images[pair]):
            raise ValueError(f'{pair}: stereo image could not be decoded')
        params = prediction_parameters(prediction)
        rows.append(dict(row, ego_body_pose=params['body_pose'].tolist(), ego_betas=params['betas'].tolist()))
        inputs_by_pair[pair] = dict(rgb_sha256=image_hashes, prediction_sha256=pred['sha256'])
    cfg = dict(read(v7.PROTOCOL), conditions=['baseline'])
    output.mkdir(parents=True, exist_ok=False)
    write(output / 'prepared.json', dict(items=rows))
    write(output / 'protocol.json', cfg)
    write(output / 'inputs.json', dict(manifest_sha256=sha(inputs), camera_sha256=list(map(sha, cameras)),
                                      prepared_sha256=sha(output / 'prepared.json'), cases=inputs_by_pair))
    fit = v7.prev.base.fit
    fit.camera_files = lambda: cameras
    fit.RUN = fit.OUT = output
    fit.Problem = PositiveDepthStart if positive_depth_start else NetworkInitialization
    sys.argv = [__file__, '--threads', '1']
    fit.main()
    model, camera = v7.prev.ref.common.setup_model()
    results = select(rows, output, model, camera, cameras, images, cfg)
    code = 0 if all(row['status'] == 'ok' for row in results) else 2
    poses = output / 'selected.npz'
    write(output / 'selection.json', dict(method_id='golden-d-2d-v3-egosmplx-init', rows=results,
                                          selected_sha256=sha(poses) if poses.is_file() else None, exit_status=code))
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--positive-depth-start', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    sys.addaudithook(v7.exclude_references)
    sys.exit(run(args.inputs.resolve(), args.output.resolve(), args.positive_depth_start))
