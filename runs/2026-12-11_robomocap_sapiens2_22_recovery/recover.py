"""Redistribute shortages within each person's official split using verified local assets."""
import argparse
from collections import defaultdict
import importlib.util
import os
from pathlib import Path

import cv2
import numpy as np

from egosmplx_pipeline.io import read, sha, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
PRIOR = ROOT / 'runs/2026-12-10_robomocap_sapiens2_22_training/prepare.py'
ORIGINAL = ROOT / 'outputs/robomocap_sapiens2_22_training_20261210'


def load_preparation():
    spec = importlib.util.spec_from_file_location('original_preparation', PRIOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_cached(row):
    folder = ORIGINAL / 'prepared_sessions' / row['path']
    path = folder / 'samples.npz'
    receipt = read(folder / 'manifest.json')
    assert receipt['source_sha256'] == sha(PRIOR) and receipt['data_sha256'] == sha(path)
    info = receipt['session']
    assert all(info[key] == row[key] for key in ('split', 'participant', 'path'))
    assert info['selected_pairs'] == row['pairs']
    with np.load(path, allow_pickle=False) as sample:
        data = {k: sample[k] for k in sample.files}
    return data, info['candidate_pairs'], info


def session_geometry(row, prep, project):
    source = ORIGINAL / 'data' / row['path']
    cameras = read(ORIGINAL / 'data' / 'calibration' / row['device'] / 'camera_calibration_server.json')['cameras']
    frames, xy, mask, health = prep.annotations(source, cameras, project)
    return source, cameras, frames, xy, mask, health


def pairs_by_session(rows, caps):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[(row['split'], row['participant'])].append(i)
    planned = [r['pairs'] for r in rows]
    result = [min(n, m) for n, m in zip(planned, caps)]
    for group, ids in groups.items():
        missing = sum(planned[i] - result[i] for i in ids)
        while missing:
            donors = [i for i in ids if result[i] < caps[i] and caps[i] >= planned[i]]
            if not donors:
                raise ValueError(f'Insufficient local pairs for {group}')
            i = min(donors, key=lambda j: (result[j] - planned[j], j))
            result[i] += 1
            missing -= 1
    return result


def link_cached(out, data):
    for filename in data['images']:
        rel = Path(str(filename))
        rel.relative_to('rgb')
        destination = out / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        source = ORIGINAL / rel
        if destination.exists():
            assert destination.samefile(source)
        else:
            os.link(source, destination)


def new_samples(out, row, geom, indices, prep):
    source, cams, frames, xy, valid, _ = geom
    flat = []
    for ec, eye in enumerate(prep.EYES):
        paths = [out / 'rgb' / row['path'] / f'{frame:06d}_{eye}.jpg' for frame in frames[indices, ec]]
        prep.extract(source, eye, frames[indices, ec], paths, prep.eye_camera(cams[f'{eye}_eye'])['size'])
        flat.append(paths)
    images = [str(p.relative_to(out)) for pair in zip(*flat) for p in pair]
    return dict(images=np.asarray(images), xy=xy[indices].reshape(-1, 22, 2),
                valid=valid[indices].reshape(-1, 22), split=np.repeat(row['split'], len(images)),
                participant=np.repeat(row['participant'], len(images)),
                eye=np.tile(prep.EYES, len(indices)), session=np.repeat(row['path'], len(images)))


def main(out):
    cv2.setNumThreads(1)
    prep = load_preparation()
    project = prep.projector()
    plan = read(ORIGINAL / 'acquisition_plan.json')
    downloads = read(ORIGINAL / 'download.json')
    assert downloads['exit_status'] == 0 and downloads['verified_bytes'] == plan['download_bytes']
    rows = plan['sessions']
    caps, data, cached, geometry = [], {}, {}, {}
    for i, row in enumerate(rows):
        path = ORIGINAL / 'prepared_sessions' / row['path'] / 'manifest.json'
        if path.is_file():
            data[i], capacity, cached[i] = read_cached(row)
        else:
            geometry[i] = session_geometry(row, prep, project)
            capacity = len(geometry[i][2])
        caps.append(capacity)
    target = pairs_by_session(rows, caps)
    ledger, samples = [], []
    for i, row in enumerate(rows):
        old = data.get(i)
        if old is not None:
            link_cached(out, old)
        old_count = len(old['images']) // 2 if old is not None else 0
        added = target[i] - old_count
        chosen = np.empty((0, 2), dtype=int)
        if added:
            geom = geometry.get(i) or session_geometry(row, prep, project)
            frames = geom[2]
            available = np.ones(len(frames), bool)
            if old is not None:
                left = [int(Path(p).stem.split('_')[0]) for p in old['images'][::2]]
                available &= ~np.isin(frames[:, 0], left)
            pool = np.flatnonzero(available)
            pick = pool[prep.sampling(geom[4][pool], added, row['split'] == 'train')]
            chosen = frames[pick]
            extra = new_samples(out, row, geom, pick, prep)
            old = extra if old is None else {k: np.concatenate((old[k], extra[k])) for k in old}
        samples.append(old)
        ledger.append(dict(path=row['path'], participant=row['participant'], split=row['split'], requested=row['pairs'],
                           eligible=caps[i], selected=target[i], reused_pairs=old_count,
                           extra_frames=chosen.tolist(),
                           head_counts=old['valid'][:, 15].reshape(-1, 2).sum(axis=0).tolist()))
    all_data = {k: np.concatenate([item[k] for item in samples]) for k in samples[0]}
    counts = {split: int((all_data['split'] == split).sum()) for split in plan['pairs_per_split']}
    assert counts == {key: 2 * count for key, count in plan['pairs_per_split'].items()}
    people = [set(all_data['participant'][all_data['split'] == key]) for key in counts]
    assert sum(map(len, people)) == len(set.union(*people))
    assert len(all_data['images']) == len(set(all_data['images']))
    assert all((out / item).is_file() for item in all_data['images'])
    path = out / 'samples.npz'
    with path.open('xb') as bundle:
        np.savez_compressed(bundle, **all_data)
    write(out / 'preparation.json', dict(exit_status=0, images=counts, dataset_sha256=sha(path),
        original_plan_sha256=sha(ORIGINAL / 'acquisition_plan.json'),
        verified_source_files=downloads['files'], sessions=ledger,
        mask_counts={key: all_data['valid'][all_data['split'] == key].sum(axis=0).tolist() for key in counts}))
    print(f'Recovered validated data: {counts}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.resolve().relative_to(ROOT / 'outputs')
    main(args.out.resolve())
