"""Recover and verify every official test RGB from the previously downloaded parts."""
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np

from data import BACK, ROOT, Records, sha, write


def main(out):
    start = time.monotonic()
    records = Records('test')
    prefix = 'UnrealEgoData_rw_test_rgb/'
    wanted = {key.split(prefix, 1)[1]: i for i, key in enumerate(records.keys)}
    assert len(wanted) == len(records.keys)
    source = ROOT / 'outputs/rw_test_completion_20261117'
    original = BACK / '.unrealego_rw_repair_cache/UnrealEgoData_rw_test_rgb/studio.tar.gz000'
    parts = [original, *(source / name for name in ('part000-tail', 'part001', 'part002', 'part003'))]
    known = json.loads((source / 'download_complete.json').read_text())['files']
    sizes = [p.stat().st_size for p in parts]
    assert sizes[0] == 7634717831 and sizes[1:] == [part['size'] for part in known]
    part_hashes = [sha(p) for p in parts]
    assert part_hashes[1:] == [part['sha256'] for part in known]
    image_dir = out / 'test_rgb'
    image_dir.mkdir()
    digests = np.empty(len(wanted), dtype='V32')
    found = set()
    with subprocess.Popen(['cat', *map(str, parts)], stdout=subprocess.PIPE) as cat:
        with subprocess.Popen(['gzip', '-dc'], stdin=cat.stdout, stdout=subprocess.PIPE) as gzip:
            cat.stdout.close()
            try:
                with tarfile.open(fileobj=gzip.stdout, mode='r|') as archive:
                    for item in archive:
                        i = wanted.get(item.name.removeprefix('./'))
                        if i is None or not item.isfile():
                            continue
                        assert i not in found, f'Duplicate test archive image at index {i}'
                        raw = archive.extractfile(item).read()
                        im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                        if im is None:
                            raise ValueError(f'Test RGB decode failed at index {i}')
                        (image_dir / f'{i:05d}.png').write_bytes(raw)
                        digests[i] = np.void(hashlib.sha256(raw).digest())
                        found.add(i)
                        if len(found) % 1000 == 0:
                            print('Extracted', len(found), '/', len(wanted), flush=True)
                with open('/dev/null', 'wb') as sink:
                    shutil.copyfileobj(gzip.stdout, sink)
            finally:
                gzip.stdout.close()
            assert gzip.wait() == 0, 'Test archive gzip validation failed'
        assert cat.wait() == 0, 'Test archive input read failed'
    assert len(found) == len(wanted), f'Incomplete test coverage: {len(found)}/{len(wanted)}'
    np.save(out / 'test_rgb_sha256.npy', digests, allow_pickle=False)
    write(out / 'test_data.json', dict(**records.summary(), archive_part_bytes=sizes,
                                      archive_part_sha256=part_hashes, decoded=len(found),
                                      elapsed_seconds=time.monotonic()-start))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
