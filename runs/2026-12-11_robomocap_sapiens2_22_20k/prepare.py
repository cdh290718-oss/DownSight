"""Extend the training split with approved new sessions and reuse held-out data."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path

import cv2
import numpy as np

from egosmplx_pipeline.io import read, sha, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
RECOVERY = ROOT / 'runs/2026-12-11_robomocap_sapiens2_22_recovery/recover.py'
PREVIOUS = ROOT / 'outputs/robomocap_sapiens2_22_training_recovery_20261211'
PLAN = RUN / 'evidence/acquisition_plan.json'


def load_recovery():
    spec = importlib.util.spec_from_file_location('official22_recovery', RECOVERY)
    recovery = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recovery)
    return recovery


def load_previous():
    archive = PREVIOUS / 'samples.npz'
    receipt = read(PREVIOUS / 'preparation.json')
    assert receipt['exit_status'] == 0 and sha(archive) == receipt['dataset_sha256']
    with np.load(archive, allow_pickle=False) as data:
        previous = {key: data[key] for key in data.files}
    assert dict(Counter(previous['split'])) == receipt['images'] == {'train': 6000, 'val': 1500, 'test': 1500}
    return previous, receipt


def link(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except FileExistsError:
        assert destination.samefile(source)


def measure_session(out, row, cameras, prep, project):
    source = out / 'data' / row['path']
    assert read(source / 'meta.json')['device_ids']['main'] == row['device']
    frames, xy, mask, health = prep.annotations(source, cameras[row['device']], project)
    return source, cameras[row['device']], frames, xy, mask, health


def extract_session(out, row, geometry, count, recovery, prep):
    frames, valid, health = geometry[2], geometry[4], geometry[5]
    selection = np.empty(0, dtype=int)
    data = None
    if count:
        sample_weights = valid.copy()
        sample_weights[:, :, 15] = False
        selection = prep.sampling(sample_weights, count, train=True)
        for view, eye in enumerate(prep.EYES):
            for frame in frames[selection, view]:
                path = out / 'rgb' / row['path'] / f'{frame:06d}_{eye}.jpg'
                if path.is_file() and not complete_jpeg(path):
                    path.unlink()
        data = recovery.new_samples(out, row, geometry, selection, prep)
        assert all(complete_jpeg(out / file) for file in data['images'])
    evidence = dict(path=row['path'], participant=row['participant'], primitive=row['primitive'], family=row['family'],
                    requested_pairs=row['pairs'], eligible_pairs=len(frames), selected_pairs=count,
                    head_valid_per_eye=valid[selection, :, 15].sum(axis=0).tolist(), **health)
    print(f"{row['path']}: {count}/{len(frames)} valid pairs selected", flush=True)
    return data, evidence


def complete_jpeg(path):
    if path.stat().st_size < 2:
        return False
    with path.open('rb') as fd:
        fd.seek(-2, os.SEEK_END)
        return fd.read() == b'\xff\xd9'


def write_samples(out, samples):
    complete = out / 'samples.npz'
    partial = complete.with_suffix('.pending')
    with partial.open('wb') as fd:
        np.savez_compressed(fd, **samples)
    partial.replace(complete)
    return sha(complete)


def main(out):
    cv2.setNumThreads(1)
    recovery = load_recovery()
    prep = recovery.load_preparation()
    project = prep.projector()
    plan = read(PLAN)
    download = read(out / 'download.json')
    assert download == dict(exit_status=0, files=plan['files'], verified_bytes=plan['download_bytes'], revision=plan['revision'])
    assert not plan['calibration']
    prior, prior_receipt = load_previous()
    rows = plan['sessions']
    held_out = set(prior['participant'][prior['split'] != 'train'])
    assert all(row['split'] == 'train' and row['participant'] not in held_out for row in rows)
    assert not (set(prior['session']) & {row['path'] for row in rows})
    cameras = {device: read(recovery.ORIGINAL / 'data' / 'calibration' / device / 'camera_calibration_server.json')['cameras']
               for device in {row['device'] for row in rows}}

    for filename in prior['images']:
        relative = Path(str(filename))
        relative.relative_to('rgb')
        link(PREVIOUS / relative, out / relative)
    link(PREVIOUS / 'joint_mapping.json', out / 'joint_mapping.json')

    samples, ledger = [prior], []
    with ThreadPoolExecutor(max_workers=3) as pool:
        geometry_jobs = [pool.submit(measure_session, out, row, cameras, prep, project) for row in rows]
        geometry = [future.result() for future in geometry_jobs]
        targets = recovery.pairs_by_session(rows, [len(item[2]) for item in geometry])
        jobs = [pool.submit(extract_session, out, row, item, count, recovery, prep)
                for row, item, count in zip(rows, geometry, targets)]
        for future in jobs:
            data, evidence = future.result()
            if data is not None:
                samples.append(data)
            ledger.append(evidence)

    archive = {key: np.concatenate([item[key] for item in samples]) for key in prior}
    counts = dict(Counter(archive['split']))
    assert counts == dict(prior_receipt['images'], train=plan['planned']['images'])
    assert len(archive['images']) == len(np.unique(archive['images']))
    people = [set(archive['participant'][archive['split'] == split]) for split in counts]
    assert sum(map(len, people)) == len(set.union(*people))
    assert set(Counter(archive['participant'][archive['split'] == 'train']).values()) == {2000}
    dataset_hash = write_samples(out, archive)
    write(out / 'preparation.json', dict(exit_status=0, images=counts, dataset_sha256=dataset_hash,
        parent_dataset_sha256=prior_receipt['dataset_sha256'], plan_sha256=sha(PLAN),
        retained_images=prior_receipt['images'], added_train_sessions=sum(item['selected_pairs'] > 0 for item in ledger),
        added_train_pairs=sum(targets), sessions=ledger,
        head_valid_images={split: int(archive['valid'][archive['split'] == split, 15].sum()) for split in counts}))
    print(f'Prepared {counts}; held-out rows reused', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.relative_to(ROOT / 'outputs')
    if (out / 'preparation.json').exists():
        parser.error('destination already contains a completed preparation')
    main(out)
