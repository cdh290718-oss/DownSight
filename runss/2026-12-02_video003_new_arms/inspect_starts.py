"""Report paired residuals at the first filter, before forearm twist selection."""
from paths_local import OUT, RUN, read, write
import sys

sys.path.insert(1,str(RUN.parent/'2026-12-02_video004_new_arms'))
from arm_job import forearm

limits=forearm.SLACK
audit={}
for key,case in read(OUT/'evaluation.json')['cases'].items():
    metrics=case['metrics']
    base=metrics['original']['pixels']
    checkpoints={}
    for name,v in metrics.items():
        if not name.startswith('hinge_'):
            continue
        deltas={k:v['pixels'][k]-base[k] for k in limits}
        checkpoints[name]=dict(delta_px=deltas,exceeded=[k for k,t in limits.items() if deltas[k]>t],
                               plane_deg=v['plane'],body_px=v['pixels']['body_px'])
    audit[key]=dict(baseline_px=base,checkpoints=checkpoints)
write(RUN/'evidence/checkpoint_pixels.json',dict(tolerances_px=limits,cases=audit,exit_status=0))
