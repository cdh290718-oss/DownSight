"""Distribute independent frames and resume completed stages."""
import concurrent.futures
import os
import subprocess
import sys
import threading
import time
from paths_local import ROOT, SOURCE, WORK, read, sha, write

GPU = threading.Lock()

def split():
    src = WORK/'all'
    rows = read(src/'evidence/frames.json')
    predictions = read(src/'predictions.json')
    receipt = read(src/'evidence/detection.json')
    assert sha(src/'predictions.json') == receipt['predictions_sha256']
    groups = []
    for i in range(0,len(rows),20):
        name = f'b{i:04d}'
        dest = WORK/name
        (dest/'evidence').mkdir(exist_ok=True,parents=True)
        if not (dest/'images').exists():
            (dest/'images').symlink_to(src/'images',target_is_directory=True)
        subset = rows[i:i+20]
        names = [r['pair']+'_'+s+'.png' for r in subset for s in ('left','right')]
        write(dest/'predictions.json',{k:predictions[k] for k in names})
        write(dest/'evidence/frames.json',subset)
        write(dest/'evidence/detection.json',dict(receipt,images=len(names),predictions_sha256=sha(dest/'predictions.json')))
        groups.append(name)
    return groups

def stage(name, step):
    d = WORK/name
    receipt = d/(step+'.done.json')
    if receipt.exists():
        return
    if step == 'hands' and (d/'hands').exists() and any((d/'hands').iterdir()):
        # WiLoR uses exclusive creation. Preserve partial attempts before retrying.
        (d/'hands').rename(d/f'hands.partial.{time.time_ns()}')
    started = time.time()
    with (d/(step+'.log')).open('a') as log:
        p = subprocess.run(['bash',str(SOURCE/'job.sh'),step],cwd=ROOT,
                           env=dict(os.environ,V8H_BATCH=name),stdout=log,stderr=subprocess.STDOUT)
    if p.returncode:
        raise RuntimeError(f'{name} {step} exit {p.returncode}')
    write(receipt,dict(start=started,elapsed_s=time.time()-started,exit_status=0))
    print(name,step,'ok',flush=True)

def batch(name):
    for step in ('prepare','fit','select','seed','early','measure'):
        stage(name,step)
    with GPU:
        stage(name,'hands')
    stage(name,'finish')

def main():
    subprocess.run([sys.executable,'-B',str(ROOT/'runss/2026-12-02_golden_d_v8h/check.py')],check=True)
    while not (WORK/'detect.status').exists():
        time.sleep(2)
    assert (WORK/'detect.status').read_text().strip()=='0'
    with concurrent.futures.ThreadPoolExecutor(max_workers=15) as pool:
        futures=[pool.submit(batch,g) for g in split()]
        errors=[]
        for f in concurrent.futures.as_completed(futures):
            try:
                f.result()
            except Exception as exc:
                print(str(exc),flush=True)
                errors.append(str(exc))
        if errors:
            raise RuntimeError(errors)
    subprocess.run([sys.executable,'-B',str(SOURCE/'encode.py')],check=True)

if __name__=='__main__':
    main()
