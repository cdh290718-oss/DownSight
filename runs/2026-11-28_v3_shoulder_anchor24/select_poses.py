"""Run v3 wrist and whole-body candidates before opening any scoring references."""
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
from anchor24 import RUN, ROOT, OUT, SAMPLE, ShoulderProblem, guard, prev, read, sha, v3, write
from shoulder_search import frame
from search import FIELDS


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    sample = {r['pair']:r for r in read(SAMPLE)['rows']}
    receipts = read(RUN/'evidence/inputs.json')
    cfg = read(OUT/'protocol.json')
    rows = read(OUT/'prepared.json')['items']
    assert all(sha(OUT/f'{name}.json') == receipts[f'{name}_sha256'] for name in ('protocol','prepared'))
    model, camera = prev.ref.common.setup_model()
    adapters = [read(p)['input_adapter'] for p in prev.ref.camera_files()]
    # The original wrist generator creates a one-frame problem internally.
    prev.base.trial.TorsoOnly = ShoulderProblem
    fit = read(OUT/'fit_complete.json')
    assert fit['exit_status'] == 0 and fit['steps'] == 20000
    pack = dict(np.load(OUT/'budget_20000.npz'))
    retry_path = OUT/'positive_start'
    retries = {}
    retry_hash = None
    primary_steps = pack['selected_step'].copy()
    if np.any(primary_steps < 0):
        retry_fit = read(retry_path/'fit_complete.json')
        assert retry_fit['exit_status'] == 0 and retry_fit['steps'] == fit['steps']
        retry_pack = dict(np.load(retry_path/'budget_20000.npz'))
        retry_hash = sha(retry_path/'budget_20000.npz')
        retries = {tuple(key):j for j,key in enumerate(retry_fit['ids'])}
        for i,key in enumerate(fit['ids']):
            if primary_steps[i] < 0 and tuple(key) in retries:
                for field in pack:
                    pack[field][i] = retry_pack[field][retries[tuple(key)]]
    selected, evidence = [], []
    for i, row in enumerate(rows):
        pair = row['pair']
        assert fit['ids'][i] == [pair, row['condition'], '2d']
        entry = dict(pair=pair, mode=row['mode'], step=int(pack['selected_step'][i]),
                     primary_step=int(primary_steps[i]), retry=bool(primary_steps[i] < 0 and tuple(fit['ids'][i]) in retries))
        evidence.append(entry)
        if entry['step'] < 0:
            entry['status'] = 'no feasible checkpoint'
            continue
        folder = ROOT/'outputs/fixed_floor24_20261123/gallery'/pair
        paths = [folder/f'{eye}.png' for eye in ('left','right')]
        assert [sha(p) for p in paths] == sample[pair]['image_sha256']
        images = [cv2.imread(str(p)) for p in paths]
        with torch.no_grad():
            arms = v3.wrist.frame_candidates(row, pack, i, model, camera, images, adapters, cfg)
            baseline = {k:pack[k][i] for k in FIELDS}
            wrist = {k:v.copy() for k,v in baseline.items()}
            for (s,e,_), options in zip(v3.wrist.ARMS, arms):
                wrist['body_pose'][[s-1,e-1]] = min(options, key=lambda o:o['loss'])['pose']
            choices, probes = frame(row, wrist, baseline, model, camera, cfg)
        assert abs(choices[0]['loss'] - pack['loss'][i]) < 2e-6
        best = min(choices, key=lambda o:o['loss'])
        entry.update(index=len(selected), selected=best['name'], status='ok', chain_probes=probes,
                     choices={o['name']:o['loss'] for o in choices})
        selected.append({k:best.get(k, baseline[k]) for k in FIELDS})
    destination = OUT/'selected.npz'
    with destination.open('xb') as f:
        np.savez_compressed(f, **{k:np.stack([p[k] for p in selected]) for k in FIELDS})
    write(RUN/'evidence/selection.json', dict(rows=evidence, selected_sha256=sha(destination),
         fit_sha256=sha(OUT/'budget_20000.npz'), steps=fit['steps'],
         elapsed_fit_s=fit['elapsed_seconds'], retry_fit_sha256=retry_hash, exit_status=0))


if __name__ == '__main__':
    sys.addaudithook(guard)
    main()
