"""Compare complete replay receipts and the independently retained runtime evidence."""
from pathlib import Path
import json
import sys
from collections import Counter
from statistics import median

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[1]
BENCH=ROOT/'outputs/v9h_v9_dv3_rw100_20261203'
OUT=ROOT/'outputs/v9h_cpu_20261203'
batch=Path(sys.argv[1])

def read(path):
    return json.loads(path.read_text())

execution=read(batch/'execution.json')
assert not any(execution['exit_codes'])
rows=[read(p) for p in sorted((batch/'rows').glob('pair*.json'))]
assert [r['key'] for r in rows]==[f'pair{i:03}' for i in range(1,101)]
assert all(r['status']==r['previous_status'] for r in rows)
reference=read(OUT/'reference/pair052.json')
assert reference['pose_sha256']==rows[51]['pose_sha256']
capture=read(OUT/'grid_audit/counts.json')
original=read(BENCH/'evidence/results.json')['summary']['v9h']
rc=BENCH/'hands.rc'
last=max((BENCH/'rows').glob('v9h_pair*.json'),key=lambda p:p.stat().st_mtime)
metrics={key:sum(r[key] for r in rows)/len(rows) for key in ('pa_mm','nonpa_mm')}
result=dict(batch=execution,metrics=metrics,original=original,states=dict(Counter(r['status'] for r in rows)),
            previous_score_window_seconds=last.stat().st_mtime-rc.stat().st_mtime,
            previous_wilor_seconds=rc.stat().st_mtime-(BENCH/'hands.driver.log').stat().st_mtime,
            median_pair_seconds={k:median(r[k] for r in rows) for k in ('original_seconds','seconds')},
            old_score_window_end=last.name, max_joint_error_delta_mm=max(r['joint_error_delta_mm'] for r in rows),
            slower_pairs=[r['key'] for r in rows if r['seconds']>r['original_seconds']],
            pair009_solo=read(OUT/'solo_final/pair009.json'),pair009_original_local_pool=capture,
            pair052_frozen_cpu=reference,rows=rows)
(RUN/'evidence/rw100.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('rows','pair009_solo','pair052_frozen_cpu')},indent=2))
