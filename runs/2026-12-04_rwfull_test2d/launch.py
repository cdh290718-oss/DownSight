"""Launch and supervise the complete single-GPU evaluation."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT / 'outputs/rwfull_test2d_20261204'


def worker():
    started = time.time()
    with (OUT/'evaluation.log').open('xb') as log:
        code = subprocess.call([sys.executable, '-u', str(RUN/'evaluate.py')], cwd=ROOT,
                               stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    status = dict(exit_code=code, elapsed_seconds=time.time()-started,
                  finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (OUT/'exit.json').write_text(json.dumps(status, indent=2)+'\n')
    return code


def launch():
    memory = int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free',
                   '--format=csv,noheader,nounits'], text=True))
    assert memory > 25000
    OUT.mkdir()
    for name in ('tmp','cache','torch','triton','cuda','mpl','hf'):
        (OUT/name).mkdir()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='0',
               OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', TMPDIR=str(OUT/'tmp'),
               XDG_CACHE_HOME=str(OUT/'cache'), TORCH_HOME=str(OUT/'torch'),
               TRITON_CACHE_DIR=str(OUT/'triton'), CUDA_CACHE_PATH=str(OUT/'cuda'),
               MPLCONFIGDIR=str(OUT/'mpl'), HF_HOME=str(OUT/'hf'))
    with (OUT/'supervisor.log').open('xb') as log:
        proc = subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'--worker'], cwd=ROOT,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, env=env)
    record = dict(pid=proc.pid, started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  gpu_free_mib=memory, baseline=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                  source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in RUN.glob('*.py')})
    (OUT/'launch.json').write_text(json.dumps(record,indent=2)+'\n')
    (RUN/'evidence/launch.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record),flush=True)


if __name__ == '__main__':
    sys.exit(worker()) if '--worker' in sys.argv else launch()
