"""Run validated v9h CPU selection independently for each archived frame."""
import concurrent.futures
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
RUN=Path(__file__).resolve().parent
OUT=ROOT/'outputs/video003_v9h_full'
python=json.loads((ROOT/'outputs/initialization_ablation_20261109/model_paths.json').read_text())['body_python']
def frame(i):
    log=OUT/'v9h_logs'/f'{i:04d}_{__import__("time").time_ns()}.log'
    status=OUT/'v9h_logs'/f'{i:04d}.json'
    if status.exists():
        return
    with log.open('x') as stream:
        proc=subprocess.run([python,'-Bu',str(RUN/'replay_frame.py'),str(i)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    lines=log.read_text().splitlines()
    if proc.returncode:
        raise RuntimeError(f'frame {i} exit {proc.returncode}, see {log.relative_to(ROOT)}')
    receipt=ROOT/lines[-1]
    result=json.loads(receipt.read_text())
    assert result['frame']==f'v003_f{i:04d}'
    status.write_text(json.dumps(dict(frame=i,receipt=str(receipt.relative_to(ROOT)),exit_status=0))+'\n')
    print(i,result['status'],flush=True)

if __name__=='__main__':
    first,last=map(int,sys.argv[1:3])
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(frame,range(first,last)))
