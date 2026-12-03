"""Verify all frame receipts and both encoded videos."""
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/video003_v9h_full'
RUN=Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text())
def main():
    rows=read(OUT/'all/evidence/frames.json')
    videos=read(OUT/'videos.json')
    assert len(rows)==792 and all(v['frames']==792 and v['pts_identical'] and v['decode_exit_status']==0 for v in videos.values())
    statuses={}
    for i,row in enumerate(rows):
        record=read(OUT/'v9h_logs'/f'{i:04d}.json')
        receipt=ROOT/record['receipt']
        data=read(receipt)
        assert data['frame']==row['pair'] and record['exit_status']==0
        statuses[data['status']]=statuses.get(data['status'],0)+1
    for i in (274,276,277,278):
        record=read(OUT/'v9h_logs'/f'{i:04d}.json')
        subprocess.run(['bash','runss/2026-12-02_golden_d_v9h/run.sh','check',record['receipt']],cwd=ROOT,check=True)
    (OUT/'verification.json').write_text(json.dumps(dict(frames=len(rows),statuses=statuses,videos=videos,exit_status=0),indent=2)+'\n')
    print('Verified 792 v9h frames and both videos')
if __name__=='__main__':main()
