"""Estimate camera-frame Head by translating a mean-shape skeleton onto one observed joint."""
from pathlib import Path
import sys
import hashlib

import numpy as np
import torch

RUN = Path(__file__).resolve().parent
PRIOR = RUN.parent / '2026-11-28_v3_shoulder_anchor24'
sys.path.insert(0, str(PRIOR))
from anchor24 import OUT, SAMPLE, prev, read, sha, write

MODES = ('fixed', 'torso_rotation', 'image_pose')


def stereo_joint(row, name, cameras):
    point = next(p for p in row['points'] if p['name'] == name)
    assert all(point['valid'])
    views = row['inputs']['views']
    assert np.allclose(views['left']['camera']['left_to_view'], np.eye(4))
    transform = np.array(views['right']['camera']['left_to_view'])
    R = transform[:3,:3].T
    center = -R @ transform[:3,3]
    left, right = [cam.camera2world_ray(np.asarray([xy]))[0] for cam,xy in zip(cameras,point['xy'])]
    right = R @ right
    matrix = np.column_stack([left, -right])
    depths, _, rank, _ = np.linalg.lstsq(matrix, center, rcond=None)
    assert rank == 2 and np.linalg.cond(matrix) < 150 and min(depths) > 0
    return (depths[0]*left + center + depths[1]*right)/2


def stats(x):
    err = np.array(x)
    return dict(n=len(err), mean=float(err.mean()), rmse=float(np.sqrt(np.mean(err**2))),
                median=float(np.median(err)), p90=float(np.percentile(err, 90)), max=float(err.max()))


def main():
    torch.set_num_threads(1)
    samples = read(SAMPLE)['rows']
    inputs = read(PRIOR/'evidence/inputs.json')
    assert sha(SAMPLE) == inputs['sample_sha256']
    assert sha(OUT/'prepared.json') == inputs['prepared_sha256']
    selection = read(PRIOR/'evidence/selection.json')
    assert sha(OUT/'selected.npz') == selection['selected_sha256']
    packs = dict(np.load(OUT/'selected.npz'))
    assert not packs['betas'].any()
    index = {r['pair']:r['index'] for r in selection['rows'] if r['mode']=='shoulder_soft' and r['status']=='ok'}
    prepared = {r['pair']:r for r in read(OUT/'prepared.json')['items'] if r['mode']=='shoulder_soft'}
    model, cam = prev.ref.common.setup_model()
    cameras = [cam(p) for p in prev.ref.camera_files()]
    assert [sha(p) for p in prev.ref.camera_files()] == inputs['camera_sha256']
    layer = model.layer['neutral']
    rest = (layer.J_regressor @ layer.v_template).detach().numpy()
    zeros = {k:np.zeros_like(v[:1]) for k,v in packs.items()}
    fk = prev.ref.full_joints(zeros, layer, 0)
    assert np.allclose(rest[:22], fk[:22], atol=2e-6)
    names = [prev.ref.common.NAMES[i] for i in prev.ref.common.OBS]
    ids = [prev.ref.common.NATIVE_IDS[i] for i in prev.ref.common.OBS]
    source_hashes = {}
    rows = []
    for split, targets, folder, cond in [('test',prev.ref.SOURCE/'reference.json',prev.base.OUT,'rw20000'),
                                         ('validation',prev.OUT/'validation_truth.json',prev.VAL,'baseline')]:
        labels_hash = read(PRIOR/'evidence/results.json')['input_sha256'][split]['truth']
        assert sha(targets) == labels_hash and sha(folder/'prepared.json') == inputs['archive'][split]['prepared']
        source_hashes[split] = dict(labels=labels_hash, head_source=inputs['archive'][split]['prepared'])
        labels = read(targets)
        official_heads = {r['pair']:r['head_position'] for r in read(folder/'prepared.json')['items'] if r['condition']==cond}
        for sample in samples:
            if sample['split'] != split:
                continue
            pair = sample['pair']
            row = prepared[pair]
            fixed = np.asarray(prev.base.trial.FIXED)
            torso = np.asarray(row['initial_body_rotation'])
            fitted = prev.ref.full_joints(packs, layer, index[pair])
            truth = np.asarray(labels[pair]['gt'])[prev.ref.common.OBS]
            auto = {n:stereo_joint(row,n,cameras) for n in ('L_Shoulder','R_Shoulder')}
            assert np.allclose(np.mean(list(auto.values()),axis=0),row['shoulder_midpoint'],atol=1e-7)
            head = np.asarray(official_heads[pair])
            for name,joint,known in zip(names, ids, truth):
                rest_offset = rest[15] - rest[joint]
                offsets = (fixed @ rest_offset, torso @ rest_offset, fitted[15] - fitted[joint])
                def errors(anchor):
                    return {k:float(1000*np.linalg.norm(anchor + offset - head)) for k,offset in zip(MODES,offsets)}
                item = dict(pair=pair,subject=sample['subject'],joint=name,official_joint=errors(known))
                if name in auto:
                    item.update(stereo_joint=errors(auto[name]), anchor_error_mm=float(1000*np.linalg.norm(auto[name]-known)))
                rows.append(item)
    assert len(samples)==24 and len(rows)==288
    summary = {}
    for name in names:
        matches = [r for r in rows if r['joint']==name]
        summary[name] = {src:{m:stats([r[src][m] for r in matches]) for m in MODES}
                         for src in ('official_joint','stereo_joint') if src in matches[0]}
    write(RUN/'evidence/results.json',dict(summary_mm=summary,rows_mm=rows,fixed_rotation=prev.base.trial.FIXED.tolist(),
          sample_sha256=sha(SAMPLE),neutral_rest_sha256=hashlib.sha256(rest.tobytes()).hexdigest(),
          selected_no_head_pose_sha256=selection['selected_sha256'],camera_sha256=inputs['camera_sha256'],
          prepared_sha256=sha(OUT/'prepared.json'),sources=source_hashes,command='bash runs/2026-11-28_joint_to_head24/run.sh measure',
          exit_status=0))


if __name__=='__main__':
    main()
