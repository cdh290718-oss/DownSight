"""Wait for the existing checkpoint, then run only the frozen validation pipeline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
TRAINING = ROOT / 'outputs/rwfull_20261203T055147Z'
OUTPUT = ROOT / 'outputs/rwfull_validation_20261204'
WORKERS = 16
SHARDS = 16


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def proc_stat(pid):
    # Fields after comm begin with field 3, state. Field 52 is the raw wait status.
    return Path('/proc/{}/stat'.format(pid)).read_text().rsplit(') ', 1)[1].split()


def wait_training():
    prior = read(TRAINING / 'job.json')
    train = prior['stages']['train']['pid']
    supervisor = prior['supervisor_pid']
    assert 'evaluate' not in prior['stages'] and not (TRAINING/'evaluate.log').exists()
    assert proc_stat(supervisor)[0] in ('T', 't')
    while True:
        child = proc_stat(train)
        assert int(child[1]) == supervisor
        if child[0] == 'Z':
            break
        time.sleep(5)
    wait_status = int(child[49])
    exit_code = os.waitstatus_to_exitcode(wait_status)
    result = read(TRAINING / 'training.json')
    hold = dict(checked_utc=utc(), train_pid=train, supervisor_pid=supervisor,
                raw_wait_status=wait_status, exit_code=exit_code, status=result,
                validation=read(TRAINING / 'validation_after.json') if exit_code == 0 else None,
                full_test_started=(TRAINING/'evaluate.log').exists())
    write(OUTPUT / 'training_exit.json', hold)
    assert not hold['full_test_started']
    # Reap the frozen Codex-launched supervisor only after the real child exit is captured.
    os.kill(supervisor, signal.SIGKILL)
    assert exit_code == 0 and result['state'] == 'completed'
    assert result['step'] == result['total_steps'] and (TRAINING/'adapter_01.safetensors').is_file()


def supervise():
    phase = 'waiting_for_weights'
    started = time.monotonic()
    status = OUTPUT / 'status.json'

    def publish(state, **extra):
        write(status, dict(state=state, phase=phase, utc=utc(), supervisor_pid=os.getpid(),
                           full_test='awaiting_user_confirmation', **extra))

    def invoke(name, args=(), gpu=False, label=None):
        label = label or name
        log_path = OUTPUT / (label + '.log')
        receipt = OUTPUT / (label + '.json')
        begin = time.monotonic()
        if name == 'release':
            command = ['bash', str(ROOT/'runss/2026-12-03_golden_d_v10h/run.sh'), 'check']
        elif name == 'detect':
            command = [model_paths['pose_python'], '-Bu', str(RUN/'detect.py'), str(TRAINING), str(OUTPUT)]
        else:
            command = [model_paths['wilor_python'] if name == 'hands' else model_paths['body_python'],
                       '-Bu', str(RUN/'stage.py'), str(OUTPUT), name, *map(str, args)]
        env = dict(common, CUDA_VISIBLE_DEVICES='0' if gpu else '')
        cwd = ROOT
        if name == 'hands':
            repo = Path(model_paths['wilor_repo'])
            (OUTPUT/'mano_data').symlink_to(repo/'mano_data', target_is_directory=True)
            cwd = OUTPUT
            env['PYTHONPATH'] = os.pathsep.join((str(ROOT), str(repo)))
        with log_path.open('xb') as log:
            result = subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
        write(receipt, dict(exit_code=result.returncode, seconds=time.monotonic()-begin))
        if result.returncode:
            raise RuntimeError('{} exited {}'.format(label, result.returncode))

    model_paths = read(ROOT/'outputs/initialization_ablation_20261109/model_paths.json')
    common = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMBA_NUM_THREADS='1',
                  TMPDIR=str(OUTPUT/'tmp'))
    for key in ('XDG_CACHE_HOME','MPLCONFIGDIR','NUMBA_CACHE_DIR','TORCH_HOME','YOLO_CONFIG_DIR',
                'CUDA_CACHE_PATH','HF_HOME','TRITON_CACHE_DIR'):
        common[key] = str(OUTPUT/'cache')
    publish('running')
    try:
        wait_training()
        phase = 'validation_detections'
        publish('running')
        invoke('release')
        invoke('detect', gpu=True)
        invoke('prepare')
        phase = 'body_fits'
        publish('running')
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            tasks = [pool.submit(invoke, name, (i,), label='{}_{}'.format(name,i))
                     for name in ('v7','dv3') for i in range(SHARDS)]
            for task in tasks:
                task.result()
        phase = 'hand_fits_and_candidates'
        publish('running')
        (OUTPUT/'hands').mkdir()
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            seed = pool.submit(invoke, 'seed')
            early = [pool.submit(invoke, 'early', (i,), label='early_{}'.format(i)) for i in range(SHARDS)]
            seed.result()
            invoke('hands', gpu=True)
            for task in early:
                task.result()
            phase = 'v10h_selection'
            publish('running')
            scores = [pool.submit(invoke, 'score', (i,j), label='score_{}_{}'.format(i,j))
                      for i in range(SHARDS) for j in (0,1)]
            for task in scores:
                task.result()
        phase = 'summarize'
        publish('running')
        invoke('summarize')
    except BaseException as exc:
        publish('failed', error=str(exc).replace(str(ROOT.parent), '<WORKSPACE>'))
        raise
    publish('completed', elapsed_seconds=time.monotonic()-started)


def launch():
    OUTPUT.mkdir()
    for name in ('cache','tmp'):
        (OUTPUT/name).mkdir()
    with (OUTPUT/'job.log').open('xb') as log:
        process = subprocess.Popen([sys.executable,'-Bu',str(Path(__file__)),'--worker'],
                                   cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    print(json.dumps(dict(supervisor_pid=process.pid, output=str(OUTPUT.relative_to(ROOT)), started_utc=utc())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true')
    args = parser.parse_args()
    (supervise if args.worker else launch)()
