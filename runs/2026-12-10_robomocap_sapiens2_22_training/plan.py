"""Choose a bounded, participant-disjoint batch of RoboMoCap sessions."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import pyarrow.parquet as pq

from egosmplx_pipeline.io import sha, write


REVISION = '9f8bd3fef17c236fd6521e47dd7ba909d76bbe9d'
REPOSITORY = 'https://huggingface.co/datasets/BitRobot/robomocap'
API = 'https://huggingface.co/api/datasets/BitRobot/robomocap'
FAMILIES = ('locomotion_primitives', 'locomotion_posture_dynamics', 'locomanipulation')
SPLIT_PEOPLE = dict(train=8, val=2, test=2)
PAIRS_PER_SESSION = 125
REQUIRED = ('videos/head_left_eye.mp4', 'videos/head_right_eye.mp4', 'videos/frame_timestamps.npz',
            'cameras/poses.npz', 'motions/smplx.npz', 'meta.json')


def tree(path):
    url = f'{API}/tree/{REVISION}/{quote(path)}?recursive=true&expand=false'
    with urlopen(url, timeout=25) as stream:
        entries = json.load(stream)
    return {row['path']: row for row in entries if row['type'] == 'file'}


def asset(row):
    path = row['path']
    item = dict(path=path, size=row['size'], url=f'{REPOSITORY}/resolve/{REVISION}/{quote(path)}')
    digest = row.get('lfs', {}).get('oid')
    if digest:
        item['sha256'] = digest
    else:
        item['git_blob_sha1'] = row['oid']
    return item


def eligible(row):
    return (row['family'] in FAMILIES and row['has_smplx'] and row['n_people'] == 1
            and row['duration_s'] and 70 <= row['duration_s'] <= 165
            and row['skeleton_valid'] is not None and row['skeleton_valid'] >= .98
            and row['sync_peak_corr'] is not None and row['sync_peak_corr'] >= .65
            and all(k in (row['videos'] or []) for k in ('head_left_eye', 'head_right_eye'))
            and row['release_path'] != 'actions/dynamic_recovery/DR03/session_007')


def select(metadata):
    source = metadata / 'sessions.parquet'
    table = pq.read_table(source).to_pylist()
    active = {split: [r for r in table if r['split'] == split] for split in SPLIT_PEOPLE}
    people = {k: {r['participant'] for r in value} for k, value in active.items()}
    assert set.intersection(*people.values()) == set()
    assert sum(map(len, people.values())) == len(set.union(*people.values()))
    aliases = {p: f'P{i:02d}' for i, p in enumerate(sorted(set.union(*people.values())), 1)}
    rows = []
    for split, source_rows in active.items():
        lines = (metadata / f'{split}.txt').read_text().splitlines()
        listed = {line.strip() for line in lines if line.strip() and not line.startswith('#')}
        assert listed == {r['release_path'] for r in source_rows}
        pool = [r for r in source_rows if eligible(r)]
        complete = [p for p in people[split] if all(any(r['participant'] == p and r['family'] == family
                                                       for r in pool) for family in FAMILIES)]
        # Prefer participants with more usable choices across the three activity groups.
        counts = Counter(r['participant'] for r in pool)
        complete.sort(key=lambda p: (-counts[p], aliases[p]))
        selected_people = complete[:SPLIT_PEOPLE[split]]
        assert len(selected_people) == SPLIT_PEOPLE[split]
        seen = Counter()
        for p in selected_people:
            for family in FAMILIES:
                candidates = [r for r in pool if r['family'] == family and r['participant'] == p]
                item = min(candidates, key=lambda r: (seen[r['primitive']],
                                                      abs(r['duration_s'] - 100.),
                                                      -r['sync_peak_corr'], r['release_path']))
                seen[item['primitive']] += 1
                rows.append(dict(split=split, participant=aliases[p], family=family, pairs=PAIRS_PER_SESSION,
                                 path=item['release_path'], device=item['device'], duration_s=item['duration_s']))
    return rows, {k: len(v) for k, v in people.items()}


def session_assets(row):
    entries = tree(row['path'])
    return [asset(entries[f"{row['path']}/{file}"]) for file in REQUIRED]


def calibration_asset(device):
    directory = f'calibration/{device}'
    return asset(tree(directory)[f'{directory}/camera_calibration_server.json'])


def main(out):
    metadata = out / 'metadata'
    rows, official_split_participants = select(metadata)
    devices = sorted({r['device'] for r in rows})
    with ThreadPoolExecutor(max_workers=8) as pool:
        all_files = list(pool.map(session_assets, rows))
        calibration = list(pool.map(calibration_asset, devices))
    for row, files in zip(rows, all_files):
        row['assets'] = files
    files = [item for values in all_files for item in values] + calibration
    assert len(files) == len({item['path'] for item in files})
    data = dict(revision=REVISION, metadata_sha256={p.name: sha(p) for p in sorted(metadata.iterdir())},
                official_split_participants=official_split_participants, sessions=rows,
                calibration=calibration, files=len(files), download_bytes=sum(item['size'] for item in files),
                pairs_per_split={split: sum(r['pairs'] for r in rows if r['split'] == split)
                                 for split in SPLIT_PEOPLE})
    write(out / 'acquisition_plan.json', data)
    print(f"{len(rows)} sessions, {len(devices)} devices, {data['download_bytes']} bytes.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    main(args.out)
