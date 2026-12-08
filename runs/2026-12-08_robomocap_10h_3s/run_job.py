"""Run the RoboMoCap adaptation with the existing DownSight environments."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import time


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def run(root, out, detector_pid, resume_hands):
    model_paths = read(root / 'outputs/initialization_ablation_20261109/model_paths.json')
    env = dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NUMBA_NUM_THREADS='1', TMPDIR=str(out / 'tmp'))
    for key in ('XDG_CACHE_HOME', 'MPLCONFIGDIR', 'NUMBA_CACHE_DIR', 'TORCH_HOME', 'YOLO_CONFIG_DIR',
                'CUDA_CACHE_PATH', 'HF_HOME', 'TRITON_CACHE_DIR'):
        env[key] = str(out / 'cache')
    (out / 'execution').mkdir(exist_ok=True)
    status = out / 'job_status.json'
    start = time.monotonic()
    phase = 'arms_and_hands' if resume_hands else 'detect'

    def publish(state, **details):
        write(status, dict(state=state, phase=phase, seconds=time.monotonic() - start, **details))
        print(state, phase, flush=True)

    def invoke(stage, shard=None, part=None):
        label = '_'.join(map(str, [x for x in (stage, shard, part) if x is not None]))
        execution = out / 'execution'
        receipt = execution / (label + '.json')
        if receipt.is_file() and read(receipt)['returncode'] == 0:
            return
        begin = time.monotonic()
        gpu = stage == 'hands'
        work = out if gpu else root
        settings = dict(env, CUDA_VISIBLE_DEVICES='0' if gpu else '')
        if gpu:
            settings['PYTHONPATH'] = os.pathsep.join([str(root), model_paths['wilor_repo']])
        if stage == 'release':
            command = ['python3', '-B', str(root / 'runss/2026-12-03_golden_d_v10h/entry.py'), 'check']
        else:
            script = 'score_window.py' if stage == 'compare' else 'run_v10h.py'
            interpreter = model_paths['wilor_python' if gpu else 'body_python']
            command = [interpreter, '-Bu', str(out / script), str(root), str(out)]
            if stage != 'compare':
                command.append(stage)
            if shard is not None:
                command += ['--shard', str(shard)]
            if part is not None:
                command += ['--part', str(part)]
        with (execution / (label + f'_{time.time_ns()}.log')).open('xb') as log:
            result = subprocess.run(command, cwd=work, env=settings, stdout=log, stderr=subprocess.STDOUT)
        write(receipt, dict(returncode=result.returncode, seconds=time.monotonic() - begin))
        if result.returncode:
            raise RuntimeError(f'{label} exited {result.returncode}')

    try:
        publish('running')
        if not resume_hands:
            while not (out / 'detections.json').is_file():
                proc = Path('/proc') / str(detector_pid) / 'stat'
                try:
                    alive = proc.read_text().rsplit(')', 1)[1].split()[0] != 'Z'
                except FileNotFoundError:
                    alive = False
                if not alive and not (out / 'detections.json').is_file():
                    raise RuntimeError('Detector exited without producing observations')
                time.sleep(3)
            invoke('release')
            phase = 'body'
            publish('running')
            invoke('prepare')
        shards = range(read(out / 'evidence/inputs.json')['shards'])
        if resume_hands:
            required = ['release', 'prepare', 'seed'] + [f'{step}_{shard}' for step in ('body', 'early') for shard in shards]
            if not all(read(out / 'execution' / (label + '.json'))['returncode'] == 0 for label in required):
                raise RuntimeError('Resume requires successful body, arm-candidate, and wrist-seed receipts')
        else:
            with ThreadPoolExecutor(max_workers=12) as pool:
                for future in [pool.submit(invoke, 'body', i) for i in shards]:
                    future.result()
        phase = 'arms_and_hands'
        publish('running')
        for name in ('hands', 'evidence'):
            (out / name).mkdir(exist_ok=True)
        if not (out / 'mano_data').is_symlink():
            (out / 'mano_data').symlink_to(Path(model_paths['wilor_repo']) / 'mano_data', target_is_directory=True)
        if resume_hands:
            invoke('hands')
        else:
            with ThreadPoolExecutor(max_workers=12) as pool:
                tasks = [pool.submit(invoke, 'early', i) for i in shards]
                invoke('seed')
                invoke('hands')
                for future in tasks:
                    future.result()
        phase = 'v10h'
        publish('running')
        with ThreadPoolExecutor(max_workers=12) as pool:
            for future in [pool.submit(invoke, 'select', i, j) for i in shards for j in (0, 1)]:
                future.result()
        phase = 'comparison'
        publish('running')
        invoke('compare')
        publish('completed')
    except Exception as exc:
        publish('failed', error=str(exc).replace(str(root), '<REPO>'))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repository', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('detector_pid', type=int)
    parser.add_argument('--resume-hands', action='store_true')
    args = parser.parse_args()
    run(args.repository, args.output, args.detector_pid, args.resume_hands)
