"""Measure the same 32 shard/part jobs with the original 16-worker limit."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import time

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('output',type=Path)
parser.add_argument('--implementation',type=Path,default=RUN.parent/'2026-12-02_golden_d_v9h/fast_cpu.py')
args = parser.parse_args()
output = args.output.resolve()
output.mkdir(parents=True,exist_ok=False)
cache = output/'cache'
cache.mkdir()
env = dict(os.environ,PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',
           OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
for key in ('XDG_CACHE_HOME','MPLCONFIGDIR','NUMBA_CACHE_DIR','TMPDIR'):
    env[key] = str(cache)
python = json.loads((ROOT/'outputs/initialization_ablation_20261109/model_paths.json').read_text())['body_python']

def invoke(job):
    shard,part = job
    start = time.monotonic()
    with (output/f'{shard}_{part}.log').open('w') as log:
        ret = subprocess.run([python,'-Bu',str(RUN/'score.py'),str(output),str(shard),str(part),
            '--implementation',str(args.implementation.resolve())],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    return dict(shard=shard,part=part,exit_status=ret.returncode,seconds=time.monotonic()-start)

start = time.monotonic()
with ThreadPoolExecutor(max_workers=16) as pool:
    jobs = list(pool.map(invoke,[(s,p) for s in range(16) for p in range(2)]))
(output/'timing.json').write_text(json.dumps(dict(workers=16,seconds=time.monotonic()-start,jobs=jobs),indent=2))
raise SystemExit(any(job['exit_status'] for job in jobs))
