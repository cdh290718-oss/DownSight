"""Launch one detached job and record real child exit statuses in local outputs."""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from data import ROOT, RUN, sha, write


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def launch(reuse_test):
    free = int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free',
                                      '--format=csv,noheader,nounits'], text=True))
    if free < 50000:
        raise RuntimeError(f'GPU has {free} MiB free. Historical full-backbone run used about 42 GiB.')
    out = ROOT / 'outputs' / ('rwfull_' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    out.mkdir()
    if reuse_test is not None:
        reuse_test = reuse_test.resolve()
        assert reuse_test.is_relative_to(ROOT / 'outputs') and (reuse_test / 'job.json').is_file()
        for name in ('test_rgb', 'test_rgb_sha256.npy', 'test_data.json'):
            (out / name).symlink_to(reuse_test / name)
    for name in ('tmp', 'cache', 'torch', 'triton', 'cuda', 'mpl', 'hf'):
        (out / name).mkdir()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='8',
               MKL_NUM_THREADS='8', TMPDIR=str(out/'tmp'), XDG_CACHE_HOME=str(out/'cache'),
               TORCH_HOME=str(out/'torch'), TRITON_CACHE_DIR=str(out/'triton'),
               CUDA_CACHE_PATH=str(out/'cuda'), MPLCONFIGDIR=str(out/'mpl'), HF_HOME=str(out/'hf'))
    command = [sys.executable, '-u', str(RUN / 'job.py'), '--worker', str(out)]
    provenance = dict(started_utc=utc(), free_gpu_mib=free, command=command,
                      reused_test_output=str(reuse_test.relative_to(ROOT)) if reuse_test else None,
                      baseline=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
                      source_sha256={p.name: sha(p) for p in [*RUN.glob('*.py'), RUN/'config.json']})
    write(out / 'launch.json', provenance)
    with (out / 'job.log').open('xb') as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    print(json.dumps(dict(output=str(out.relative_to(ROOT)), supervisor_pid=process.pid,
                          started_utc=provenance['started_utc'])))


def supervise(out):
    launch_record = json.loads((out / 'launch.json').read_text())
    sources = launch_record['source_sha256']
    reused_test_output = launch_record['reused_test_output']
    stages = {}

    def publish(stage):
        write(out / 'job.json', dict(state=stage, supervisor_pid=os.getpid(), updated_utc=utc(),
                                     reused_test_output=reused_test_output, stages=stages))

    def spawn(name, script):
        assert all(sha(RUN / file) == expected for file, expected in sources.items())
        with (out / f'{name}.log').open('xb') as log:
            process = subprocess.Popen([sys.executable, '-u', str(RUN / script), str(out)],
                                       cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        stages[name] = dict(pid=process.pid, started_utc=utc())
        return process

    running = {'train': spawn('train', 'train.py')}
    if not reused_test_output:
        running['extract_test'] = spawn('extract_test', 'extract_test.py')
    publish('training')
    while running:
        for name, process in list(running.items()):
            status = process.poll()
            if status is None:
                continue
            stages[name].update(exit_code=status, finished_utc=utc())
            del running[name]
            publish('training' if 'train' in running else 'waiting_for_test_data')
        if running:
            time.sleep(5)
    if any(stage['exit_code'] for stage in stages.values()):
        publish('failed')
        return 1
    if reused_test_output:
        prior_status = ROOT / reused_test_output / 'job.json'
        publish('waiting_for_test_data')
        while True:
            prior = json.loads(prior_status.read_text())
            extraction = prior['stages']['extract_test']
            if 'exit_code' in extraction:
                stages['extract_test'] = extraction
                if extraction['exit_code']:
                    publish('failed')
                    return 1
                break
            try:
                os.kill(prior['supervisor_pid'], 0)
            except ProcessLookupError:
                publish('failed')
                raise RuntimeError('Reused extraction supervisor exited before recording a result')
            time.sleep(10)
    evaluation = spawn('evaluate', 'evaluate.py')
    publish('testing')
    status = evaluation.wait()
    stages['evaluate'].update(exit_code=status, finished_utc=utc())
    publish('failed' if status else 'completed')
    return status


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--reuse-test', type=Path)
    args = parser.parse_args()
    if args.worker:
        sys.exit(supervise(args.worker))
    launch(args.reuse_test)
