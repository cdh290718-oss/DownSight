"""Use completed EgoSMPLX predictions with the archived v7 input to DV10h."""
import argparse
from pathlib import Path
import runpy
import sys

from egosmplx_pipeline.io import read, sha, write

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
NETWORK_RUN = RUN.parent / '2026-12-04_dv3_egosmplx_init'
ORIGINAL = ROOT / 'outputs/rwfull_validation_20261204'


def prepare(network, output):
    snapshots = read(network / 'validation_inputs.json')
    photos = read(ORIGINAL / 'evidence/inputs.json')
    seen = set()
    for shard, source in snapshots['shards'].items():
        path = network / 'manifests' / (shard + '.json')
        assert sha(path) == source['new_manifest_sha256']
        data = read(path)
        folder = ORIGINAL / 'body' / shard
        bundle = read(ORIGINAL / 'body' / f'input_{shard}.json')
        baseline = read(folder / 'inputs.json')
        assert sha(folder / 'prepared.json') == baseline['solver_input_sha256']
        assert sha(ORIGINAL / 'body' / f'input_{shard}.json') == baseline['source_sha256']
        assert list(map(sha, map(Path, data['cameras']))) == baseline['camera_sha256'] == photos['cameras']
        rows = read(folder / 'prepared.json')['items']
        assert len(data['items']) == len(bundle['items']) == len(rows)
        for item, original, row in zip(data['items'], bundle['items'], rows):
            pair = row['pair']
            assert pair == original['pair'] == item['dv3']['pair'] and pair not in seen
            assert item['images'] == original['images'] == photos['cases'][pair]['paths']
            assert item['dv3']['points'] == row['points'] and item['dv3']['inputs'] == row['inputs']
            seen.add(pair)
            item['dv3'] = row
        manifest = output / 'manifests' / f'{shard}.json'
        write(manifest, data)
        source.update(new_manifest_sha256=sha(manifest), v7_prepared_sha256=sha(folder / 'prepared.json'))
    assert seen == set(photos['cases'])
    write(output / 'validation_inputs.json', snapshots)
    return list(snapshots['shards'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('network', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    output = args.output.resolve()
    legacy = runpy.run_path(str(NETWORK_RUN / 'validate.py'))
    status = legacy['run_shards'](output, prepare(args.network.resolve(), output), args.workers)
    if status == 2:
        status = legacy['retry'](output, args.workers)
    sys.exit(status)
