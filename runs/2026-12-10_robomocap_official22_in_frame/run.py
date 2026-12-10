"""Execute the in-frame v10h rerun with the existing local interpreters."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
from time import monotonic, time_ns

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]


def read(path):
    return json.loads(path.read_text())


def write(path, payload):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(payload, indent=2) + '\n')
    temp.replace(path)


def run(out):
    start = monotonic()
    paths = read(ROOT / 'outputs/initialization_ablation_20261109/model_paths.json')
    for name in ('execution', 'body', 'poses', 'evidence', 'hands', 'tmp', 'cache'):
        (out / name).mkdir()
    (out / 'mano_data').symlink_to(Path(paths['wilor_repo']) / 'mano_data', target_is_directory=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NUMBA_NUM_THREADS='1', PYTHONPATH=str(ROOT), TMPDIR=str(out / 'tmp'))
    for name in ('NUMBA_CACHE_DIR', 'MPLCONFIGDIR', 'XDG_CACHE_HOME', 'TORCH_HOME',
                 'YOLO_CONFIG_DIR', 'CUDA_CACHE_PATH', 'HF_HOME', 'TRITON_CACHE_DIR'):
        env[name] = str(out / 'cache')
    phase = 'prepare'
    completed = {}

    def status(state='running', **extra):
        write(out / 'job_status.json', dict(state=state, phase=phase, completed=completed,
                                          elapsed_s=monotonic() - start, **extra))

    def execute(stage, shard=None, part=None):
        use_gpu = stage == 'hands'
        options = env.copy()
        if use_gpu:
            options.update(CUDA_VISIBLE_DEVICES='0',
                           PYTHONPATH=os.pathsep.join([str(ROOT), paths['wilor_repo']]))
        if stage == 'release':
            command = ['bash', 'runss/2026-12-03_golden_d_v10h/run.sh', 'check']
        else:
            interpreter = paths['wilor_python' if use_gpu else 'body_python']
            command = [interpreter, '-Bu', str(RUN / 'experiment.py'), stage, str(out)]
            if shard is not None:
                command.extend(['--shard', str(shard)])
            if part is not None:
                command.extend(['--part', str(part)])
        label = '_'.join(str(v) for v in (stage, shard, part) if v is not None)
        log = out / 'execution' / f'{label}_{time_ns()}.log'
        began = monotonic()
        with log.open('xb') as stream:
            result = subprocess.run(command, cwd=out if use_gpu else ROOT, env=options,
                                    stdout=stream, stderr=subprocess.STDOUT)
        write(out / 'execution' / f'{label}.json', dict(
            returncode=result.returncode, seconds=monotonic()-began, log=log.name))
        if result.returncode != 0:
            raise RuntimeError(f'{label} exited {result.returncode}, see execution/{log.name}')
        return stage

    def group(pool, jobs):
        for task in as_completed([pool.submit(execute, *job) for job in jobs]):
            stage = task.result()
            completed[stage] = completed.get(stage, 0) + 1
            status()

    try:
        status()
        execute('release')
        execute('prepare')
        count = read(out / 'evidence/inputs.json')['shards']
        with ThreadPoolExecutor(max_workers=18) as pool:
            phase = 'body'
            status()
            group(pool, [('body', i) for i in range(count)])
            phase = 'arms_and_hands'
            status()
            execute('seed')
            group(pool, [('hands',)] + [('early', i) for i in range(count)])
            phase = 'select'
            status()
            group(pool, [('select', i, j) for i in range(count) for j in (0, 1)])
            phase = 'verify'
            status()
            group(pool, [('score_core',), ('render',)])
        result = read(out / 'comparison.json')['summary']
        assert result['pairs'] == read(out / 'render_verification.json')['video']['frames'] == 90
        phase = 'done'
        status('completed', body_scores=result)
    except Exception as err:
        status('failed', error=str(err).replace(str(ROOT), '<WORKSPACE>'))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    run(args.out.resolve())
