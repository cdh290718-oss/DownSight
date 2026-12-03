"""Time a fresh 100-pair v9h CPU replay, with bounded shard parallelism."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('directory',type=Path)
p.add_argument('--workers',type=int,default=16)
args=p.parse_args()
out=args.directory.resolve()
out.mkdir(parents=True,exist_ok=False)
jobs=[]
for shard in range(8):
    items=json.loads((ROOT/'outputs/golden_d_v7_rw100'/f'input_{shard}.json').read_text())['items']
    for partition in range(2):
        keys=[r['pair'] for r in items[partition::2]]
        jobs.append((shard,partition,keys))

def execute(job):
    shard,part,keys=job
    with (out/f'shard_{shard}_{part}.log').open('w') as log:
        return subprocess.call(['bash',str(RUN/'run.sh'),str(shard),str(out/'rows'),*keys],
                               stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)

start=monotonic()
with ThreadPoolExecutor(max_workers=args.workers) as pool:
    codes=list(pool.map(execute,jobs))
report=dict(wall_seconds=monotonic()-start,workers=args.workers,exit_codes=codes)
(out/'execution.json').write_text(json.dumps(report,indent=2))
print(report,flush=True)
raise SystemExit(int(any(codes)))
