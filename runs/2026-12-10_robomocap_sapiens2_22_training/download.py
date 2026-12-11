"""Acquire the exact files listed in the approved acquisition manifest."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import time
from urllib.request import urlopen

from egosmplx_pipeline.io import read, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
PLAN = RUN / 'evidence/acquisition_plan.json'


def checksum(path, item):
    digest = hashlib.sha256() if 'sha256' in item else hashlib.sha1()
    if 'sha256' not in item:
        digest.update(f"blob {item['size']}\0".encode())
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path, item):
    expected = item.get('sha256', item.get('git_blob_sha1'))
    assert path.stat().st_size == item['size'] and len(expected) in (40, 64)
    assert checksum(path, item) == expected, item['path']


def fetch(root, item):
    path = root / item['path']
    path.resolve().relative_to(root.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        verify(path, item)
        return item['size']
    partial = path.with_name(path.name + '.pending')
    if partial.is_file():
        try:
            verify(partial, item)
        except AssertionError:
            partial.unlink()
        else:
            os.link(partial, path)
            partial.unlink()
            return item['size']
    for i in range(3):
        try:
            with urlopen(item['url'], timeout=90) as response, partial.open('xb') as output:
                remaining = item['size']
                while remaining:
                    data = response.read(min(4 * 1024**2, remaining))
                    if not data:
                        raise IOError(f"Incomplete response for {item['path']}")
                    output.write(data)
                    remaining -= len(data)
                assert not response.read(1)
            verify(partial, item)
            os.link(partial, path)
            partial.unlink()
            return item['size']
        except FileExistsError:
            raise
        except (OSError, AssertionError) as error:
            if partial.exists():
                partial.unlink()
            if i == 2:
                raise
            print(f"Retry {i + 1} for {item['path']}: {type(error).__name__}", flush=True)
            time.sleep(i + 1)


def main(out, plan_path=PLAN):
    plan = read(plan_path)
    assets = [a for row in plan['sessions'] for a in row['assets']] + plan['calibration']
    assert len(assets) == plan['files'] == len({a['path'] for a in assets})
    assert sum(a['size'] for a in assets) == plan['download_bytes']
    total = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, length in enumerate(pool.map(lambda a: fetch(out / 'data', a), assets), 1):
            total += length
            if i % 12 == 0 or i == len(assets):
                print(f'Verified {i}/{len(assets)} files, {total} bytes.', flush=True)
    assert total == plan['download_bytes']
    write(out / 'download.json', dict(exit_status=0, files=len(assets), verified_bytes=total,
                                      revision=plan['revision']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--plan', type=Path, default=PLAN)
    args = parser.parse_args()
    args.out.resolve().relative_to(ROOT / 'outputs')
    main(args.out.resolve(), args.plan.resolve())
