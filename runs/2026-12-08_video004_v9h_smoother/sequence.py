"""Fit independent Video 004 batches with resumable receipts and a shared GPU."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import subprocess
import threading
import time

from paths_local import ROOT, SOURCE, WORK, read, sha, write

GPU = threading.Lock()
BATCH_SIZE = 20


def groups():
    src = WORK/'all'
    frames = read(src/'evidence/frames.json')
    predictions = read(src/'predictions.json')
    receipt = read(src/'evidence/detection.json')
    assert sha(src/'predictions.json') == receipt['predictions_sha256']
    for first in range(0, len(frames), BATCH_SIZE):
        name = f'b{first:04d}'
        dest = WORK/name
        (dest/'evidence').mkdir(exist_ok=True, parents=True)
        if not (dest/'images').exists():
            (dest/'images').symlink_to(src/'images', target_is_directory=True)
        rows = frames[first:first+BATCH_SIZE]
        names = [r['pair']+'_'+s+'.png' for r in rows for s in ('left','right')]
        if not (dest/'evidence/detection.json').exists():
            write(dest/'predictions.json', {k:predictions[k] for k in names})
            write(dest/'evidence/frames.json', rows)
            write(dest/'evidence/detection.json',
                  dict(receipt, images=len(names), predictions_sha256=sha(dest/'predictions.json')))
        yield name


def stage(name, step):
    dest = WORK/name
    receipt = dest/(step+'.done.json')
    if receipt.exists():
        return
    if step == 'hands' and (dest/'hands').exists() and any((dest/'hands').iterdir()):
        (dest/'hands').rename(dest/f'hands.partial.{time.time_ns()}')
    started = time.monotonic()
    with (dest/(step+'.log')).open('a') as stream:
        process = subprocess.run(['bash', str(SOURCE/'job.sh'), step], cwd=ROOT,
                                 env=dict(os.environ, V8H_BATCH=name), stdout=stream, stderr=subprocess.STDOUT)
    if process.returncode:
        raise RuntimeError(f'{name} {step} exit {process.returncode}')
    write(receipt, dict(elapsed_s=time.monotonic()-started, exit_status=0))
    print(name, step, 'ok', flush=True)


def batch(name):
    for step in ('prepare', 'fit', 'select', 'seed', 'early', 'measure'):
        stage(name, step)
    with GPU:
        stage(name, 'hands')
    stage(name, 'finish')


def main():
    workers = int(os.environ.get('DOWNSIGHT_VIDEO004_WORKERS', 35))
    errors = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(batch, name) for name in groups()]
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                print(str(exc), flush=True)
                errors.append(str(exc))
    if errors:
        raise RuntimeError(errors)


if __name__ == '__main__':
    main()
