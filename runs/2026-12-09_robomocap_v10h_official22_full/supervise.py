"""Run and log the full clip job as a detached single-GPU workflow."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import time

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]


def read(path):
    return json.loads(path.read_text())


def write(path, payload):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def supervise(out):
    start = time.monotonic()
    logs = out / 'execution'
    paths = read(ROOT / 'outputs/initialization_ablation_20261109/model_paths.json')
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1',
               CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMBA_NUM_THREADS='1', TMPDIR=str(out / 'tmp'))
    for key in ('NUMBA_CACHE_DIR','MPLCONFIGDIR','XDG_CACHE_HOME','TORCH_HOME',
                'YOLO_CONFIG_DIR','CUDA_CACHE_PATH','HF_HOME','TRITON_CACHE_DIR'):
        env[key] = str(out / 'cache')
    phase = 'preflight'
    completed = {}

    def status(state='running', **kwargs):
        write(out / 'job_status.json', dict(
            state=state, phase=phase, pid=os.getpid(), elapsed_s=time.monotonic()-start,
            completed=completed, temporal_smoothing=False, **kwargs,
        ))

    def execute(stage, shard=None, part=None):
        label = '_'.join(str(k) for k in (stage, shard, part) if k is not None)
        receipt = logs / (label + '.json')
        if receipt.exists() and read(receipt)['returncode'] == 0:
            return label
        if stage == 'prepare' and (logs / 'prepare.rc').exists():
            rc = int((logs / 'prepare.rc').read_text())
            if rc != 0:
                raise RuntimeError('prepare preflight failed; see execution/prepare.log')
            write(receipt, dict(returncode=0, reused_preflight=True))
            return label
        settings = env.copy()
        cwd = ROOT
        if stage == 'release':
            command = ['bash', 'runss/2026-12-03_golden_d_v10h/run.sh', 'check']
        elif stage in ('score', 'render'):
            script = out / 'score_window.py' if stage == 'score' else RUN / 'render_raw.py'
            args = [str(ROOT), str(out)] if stage == 'score' else [str(out)]
            command = [paths['body_python'], '-Bu', str(script), *args]
        else:
            interpreter = paths['body_python']
            if stage == 'hands':
                interpreter = paths['wilor_python']
                settings['CUDA_VISIBLE_DEVICES'] = '0'
                settings['PYTHONPATH'] = os.pathsep.join([str(ROOT), paths['wilor_repo']])
                cwd = out
            command = [interpreter, '-Bu', str(RUN / 'fit_clip.py'), stage, str(out)]
            if shard is not None:
                command += ['--shard', str(shard)]
            if part is not None:
                command += ['--part', str(part)]
        began = time.monotonic()
        log = logs / f'{label}_{time.time_ns()}.log'
        with log.open('xb') as stream:
            proc = subprocess.run(command, env=settings, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT)
        write(receipt, dict(returncode=proc.returncode, seconds=time.monotonic()-began,
                            log=str(log.relative_to(out))))
        if proc.returncode:
            raise RuntimeError(f'{label} exited {proc.returncode}; see {log.relative_to(out)}')
        return label

    def group(pool, stages):
        tasks = {pool.submit(execute, *args): args[0] for args in stages}
        for done in as_completed(tasks):
            stage = tasks[done]
            done.result()
            completed[stage] = completed.get(stage, 0) + 1
            status()

    try:
        status()
        execute('release')
        execute('prepare')
        count = read(out / 'evidence/inputs.json')['shards']
        phase = 'body'
        status(expected_shards=count)
        with ThreadPoolExecutor(max_workers=9) as pool:
            group(pool, [('body', i) for i in range(count)])
        phase = 'arms_and_hands'
        status(expected_shards=count)
        execute('seed')
        (out / 'mano_data').symlink_to(Path(paths['wilor_repo']) / 'mano_data', target_is_directory=True)
        with ThreadPoolExecutor(max_workers=9) as pool:
            group(pool, [('hands',)] + [('early', i) for i in range(count)])
        phase = 'v10h_selection'
        status(expected_parts=2*count)
        (out / 'poses').mkdir()
        with ThreadPoolExecutor(max_workers=10) as pool:
            group(pool, [('select', i, j) for i in range(count) for j in (0, 1)])
        phase = 'render'
        status()
        execute('render')
        phase = 'score'
        status()
        execute('score')
        video = read(out/'render_verification.json')['video']
        scores = read(out/'comparison.json')['summary']
        assert video['frames'] == scores['pairs'] == 90
        phase = 'done'
        status('completed', video=video, body_scores=scores)
    except Exception as exc:
        status('failed', error=str(exc).replace(str(ROOT), '<WORKSPACE>'))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    supervise(args.output.resolve())
