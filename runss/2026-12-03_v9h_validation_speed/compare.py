"""Compare a complete fresh CPU run with the published 200-pair evidence."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
BASE = RUN.parent/'2026-12-03_v9h_cpu_validation200/evidence'
ARCHIVE = ROOT/'outputs/v9h_cpu_validation200_20261203'


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def forearm_times(folder, pattern):
    times = {}
    for path in folder.glob(pattern):
        for line in path.read_text().splitlines():
            if line.startswith('Forearm '):
                _,key,value = line.split()
                if key in times:
                    raise ValueError('Duplicate forearm timing for '+key)
                times[key] = float(value)
    return times


def compare(folder):
    original = load(BASE/'results.json')['rows']
    timing = load(folder/'timing.json')
    assert len(timing['jobs'])==32 and all(job['exit_status']==0 for job in timing['jobs'])
    new = {path.stem:load(path) for path in (folder/'rows').glob('*.json')}
    assert set(new)==set(original)=={f'val{i:03d}' for i in range(1,201)}
    fields = ('status','choice','matched','pose_sha256','pairs','pa_mm','nonpa_mm','joint_errors_mm','joint_pa_mm')
    rows = {}
    old_forearm = forearm_times(ARCHIVE,'score_*_*.log')
    new_forearm = forearm_times(folder,'*_*.log')
    assert old_forearm.keys()==new_forearm.keys()==new.keys()
    for index,key in enumerate(sorted(original)):
        old,now = original[key]['v9h'],new[key]
        path = Path(str(index%16))/'v9h'/(key+'_forearm.json')
        row = dict(differences=[k for k in fields if old[k]!=now[k]], status=now['status'],
                   old_pose_sha256=old['pose_sha256'],new_pose_sha256=now['pose_sha256'],
                   old_forearm_sha256=digest(ARCHIVE/path),new_forearm_sha256=digest(folder/path),
                   pairs=now['pairs'],witnessed_rejections=now['witnessed_rejections'])
        for label,data,forearm in [('old',old,old_forearm),('new',now,new_forearm)]:
            row[label+'_time_s'] = dict(forearm=forearm[key],selection=data['seconds'],
                                        coarse=data['coarse_seconds'],joint=data['joint_seconds'])
        rows[key] = row
    old_wall = load(BASE/'timing.json')['wall_seconds']
    totals = {phase:{stage:sum(row[phase+'_time_s'][stage] or 0 for row in rows.values())
                     for stage in ('forearm','selection','coarse','joint')} for phase in ('old','new')}
    return dict(frames=len(rows),compared_fields=fields,identical_rows=sum(not x['differences'] for x in rows.values()),
                identical_forearms=sum(x['old_forearm_sha256']==x['new_forearm_sha256'] for x in rows.values()),
                old_wall_s=old_wall,new_cpu_wall_s=timing['seconds'],workers=timing['workers'],jobs=timing['jobs'],
                cumulative_s=totals,new_status_counts=Counter(x['status'] for x in new.values()),
                means_mm={key:mean(v[key] for v in new.values()) for key in ('pa_mm','nonpa_mm')},rows=rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    result = compare(args.batch)
    with args.output.open('x') as f:
        json.dump(result,f,indent=2)
        f.write('\n')
    raise SystemExit(result['identical_rows']!=200 or result['identical_forearms']!=200)
