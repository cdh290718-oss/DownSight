"""Plan additional training sessions by participant and action coverage."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import time
from urllib.error import HTTPError, URLError

import pyarrow.parquet as pq

from egosmplx_pipeline.io import read, sha, write


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'outputs/robomocap_sapiens2_22_training_20261210'
PRIOR_PLAN = ROOT / 'runs/2026-12-10_robomocap_sapiens2_22_training/plan.py'
SESSIONS_PER_PERSON = 8
PAIRS_PER_SESSION = 125


def eligible(row):
    return (row['has_smplx'] and row['n_people'] == 1 and row['duration_s'] is not None
            and 35 <= row['duration_s'] <= 165 and row['skeleton_valid'] is not None and row['skeleton_valid'] >= .98
            and row['sync_peak_corr'] is not None and row['sync_peak_corr'] >= .65
            and all(name in (row['videos'] or []) for name in ('head_left_eye', 'head_right_eye')))


def choose(rows, preserved):
    people = sorted({row['participant'] for row in rows})
    occupied = {row['release_path'] for row in preserved}
    seen_families = Counter(row['family'] for row in preserved)
    seen_primitives = Counter(row['primitive'] for row in preserved)
    person_count = Counter(row['participant'] for row in preserved)
    person_family = Counter((row['participant'], row['family']) for row in preserved)
    pool = {p: [row for row in rows if row['participant'] == p and eligible(row)] for p in people}
    selected = []
    for count in range(SESSIONS_PER_PERSON):
        for person in people:
            if person_count[person] > count:
                continue
            candidates = [item for item in pool[person] if item['release_path'] not in occupied]
            item = min(candidates, key=lambda row: (
                seen_primitives[row['primitive']], person_family[person, row['family']],
                seen_families[row['family']], abs(row['duration_s'] - 90),
                -row['sync_peak_corr'], row['release_path'],
            ))
            selected.append(item)
            occupied.add(item['release_path'])
            seen_families[item['family']] += 1
            seen_primitives[item['primitive']] += 1
            person_count[person] += 1
            person_family[person, item['family']] += 1
    assert set(person_count.values()) == {SESSIONS_PER_PERSON}
    return selected


def summary(rows):
    return dict(sessions=len(rows), participants=len({row['participant'] for row in rows}),
                primitives=len({row['primitive'] for row in rows}), families=dict(sorted(Counter(row['family'] for row in rows).items())),
                images=2 * PAIRS_PER_SESSION * len(rows))


def retry(call, item):
    for attempt in range(3):
        try:
            return call(item)
        except (HTTPError, URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def main(out):
    original = read(SOURCE / 'acquisition_plan.json')
    spec = importlib.util.spec_from_file_location('prior_acquisition_plan', PRIOR_PLAN)
    prior = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    metadata = SOURCE / 'metadata/sessions.parquet'
    assert original['revision'] == prior.REVISION and sha(metadata) == original['metadata_sha256'][metadata.name]
    catalog = pq.read_table(metadata).to_pylist()
    rows = [row for row in catalog if row['split'] == 'train']
    held_out = {row['participant'] for row in catalog if row['split'] in ('val', 'test')}
    assert not ({row['participant'] for row in rows} & held_out)
    aliases = {person: f'P{i:02d}' for i, person in enumerate(sorted({row['participant'] for row in catalog}), 1)}
    by_path = {row['release_path']: row for row in rows}
    preserved = [by_path[row['path']] for row in original['sessions'] if row['split'] == 'train']
    new = choose(rows, preserved)
    assert len(new) == 56 and summary(preserved + new)['images'] == 20_000
    requested = [dict(path=row['release_path'], split='train', participant=aliases[row['participant']],
                      family=row['family'], primitive=row['primitive'], pairs=PAIRS_PER_SESSION,
                      device=row['device'], duration_s=row['duration_s']) for row in new]
    existing_calibration = {item['path'].split('/')[1] for item in original['calibration']}
    devices = sorted({row['device'] for row in requested} - existing_calibration)
    print(f'Planning {len(requested)} new sessions: {summary(preserved + new)}', flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for row, files in zip(requested, pool.map(lambda row: retry(prior.session_assets, row), requested)):
            row['assets'] = files
        calibration = list(pool.map(lambda device: retry(prior.calibration_asset, device), devices))
    assets = [asset for row in requested for asset in row['assets']] + calibration
    assert len(assets) == len({asset['path'] for asset in assets})
    assert not ({asset['path'] for asset in assets} & {item['path'] for row in original['sessions'] for item in row['assets']})
    result = dict(revision=prior.REVISION, metadata_sha256=sha(metadata), before=summary(preserved),
                  planned=summary(preserved + new), added=summary(new),
                  sessions=requested, calibration=calibration, files=len(assets),
                  download_bytes=sum(asset['size'] for asset in assets),
                  pairs_per_split={'train': 7000}, validation_test_source='previous_6000_image_training',
                  payload_download_started=False)
    write(out / 'acquisition_plan.json', result)
    print(f"Planned {result['files']} files, {result['download_bytes']} bytes", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.relative_to(ROOT / 'outputs')
    main(out)
