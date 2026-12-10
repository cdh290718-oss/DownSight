"""Complete the remaining selections in parallel and verify the final video."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
from time import monotonic, time, time_ns

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def finish(out, workers):
    start = monotonic()
    logs = out/'execution'
    original = read(out/'job_status.json')
    prior_elapsed = max(original["elapsed_s"], time() - (logs/"release.json").stat().st_mtime)
    paths = read(ROOT/'outputs/initialization_ablation_20261109/model_paths.json')
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1',
               CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMBA_NUM_THREADS='1', TMPDIR=str(out/'tmp'))
    for name in ('NUMBA_CACHE_DIR', 'MPLCONFIGDIR', 'XDG_CACHE_HOME'):
        env[name] = str(out/'cache')
    shards = read(out/'evidence/inputs.json')['shards']
    assert all(read(logs/f'early_{i}.json')['returncode'] == 0 for i in range(shards))
    assert read(logs/'hands.json')['returncode'] == 0
    keys = [(i, item['pair']) for i in range(shards)
            for item in read(out/'body'/f'input_{i}.json')['items']]
    assert len(keys) == 90
    completed = sum((out/'rows'/f'{k}.json').exists() for _, k in keys)
    phase = 'v10h_selection'

    def status(state='running', **details):
        write(out/'job_status.json', dict(state=state, phase=phase, pid=os.getpid(),
              elapsed_s=prior_elapsed+monotonic()-start,
              completed_frames=completed, expected_frames=len(keys),
              temporal_smoothing=False, scheduler='individual_frames', **details))

    def execute(label, script, *params):
        log = logs/f'{label}_{time_ns()}.log'
        command = [paths['body_python'], '-Bu', str(script), *map(str, params)]
        begin = monotonic()
        with log.open('xb') as stream:
            process = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        write(logs/f'{label}.json', dict(returncode=process.returncode, seconds=monotonic()-begin,
              log=str(log.relative_to(out))))
        if process.returncode:
            raise RuntimeError(f'{label} exited {process.returncode}; see {log.relative_to(out)}')

    try:
        status()
        pending = [(i, k) for i, k in keys if not (out/'rows'/f'{k}.json').exists()]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(execute, f'frame_{key}', RUN/'select_frame.py', out, i, key)
                    for i, key in pending]
            for job in as_completed(jobs):
                job.result()
                completed += 1
                status()
        assert completed == len(keys)
        phase = 'render'
        status()
        execute('render', RUN/'render_raw.py', out)
        phase = 'score'
        status()
        execute('score', out/'score_window.py', ROOT, out)
        phase = 'verify'
        status()
        execute('verify', RUN/'verify.py', out)
        phase = 'done'
        result = read(out/'fit_shape_comparison.json')
        assert result['frames'] == completed
        status('completed', video=result['video'])
    except Exception as exc:
        status('failed', error=str(exc).replace(str(ROOT), '<WORKSPACE>'))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=28)
    args = parser.parse_args()
    finish(args.out.resolve(), args.workers)
