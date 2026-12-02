"""Summarize the paired selections; verify all final OBJ and figure digests."""
import hashlib
import json
from pathlib import Path

RUN=Path(__file__).resolve().parent
OUT=RUN.parents[1]/'outputs/arm_no_fold_gate'
PREV=RUN.parent/'2026-12-02_arm_fold_tolerance'

def read(p):
    return json.loads(p.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    summary={}
    for clip in ('003','004'):
        assert int((OUT/f'{clip}.status').read_text())==0
        p=RUN/'evidence'/f'video{clip}.json'
        data=read(p)
        published=read(PREV/'evidence'/p.name)
        assert sha(PREV/'evidence'/p.name)==data['previous_evidence_sha256']
        assert set(published['cases'])==set(data['cases']) and len(data['cases'])==4
        for key,v in data['cases'].items():
            h=v['hinge']
            if h['before']['index']==h['after']['index']:
                assert h['obj_sha256']==published['cases'][key]['hinge']['obj_sha256']
            else:
                assert sha(OUT/clip/(key+'_final.obj'))==h['obj_sha256']
                for k in ('mesh_projection','full_render'):
                    ref=h['render'][k]
                    assert sha(RUN/'assets'/ref['name'])==ref['sha256']
        summary[clip]={}
        for mode in ('hinge','control'):
            rows={k:v[mode] for k,v in data['cases'].items()}
            summary[clip][mode]=dict(changed=[k for k,v in rows.items() if v['before']['index']!=v['after']['index']],
                locally_eligible_before=sum(v['local_before'] for v in rows.values()),
                locally_eligible_after=sum(v['local_after'] for v in rows.values()))
    name='v003_new03_forearm.json'
    old_trials=read(OUT.parent/'arm_fold_tolerance/003'/name)['trials']
    trials=read(OUT/'003'/name)['trials']
    local=[]
    for i,(a,b) in enumerate(zip(old_trials,trials)):
        if b['passes']:
            u,v=b['body'],b['hand']
            local.append(dict(index=i,previously_passed=a['passes'],right_axis_deg=v['elbow']['right']['hinge_to_stereo_plane_deg'],
                  right_shoulder_intersections=v['sides']['right']['count'],right_wrist_deg=v['sides']['right']['wrist_local_deg'],
                  score=u['sharp']+v['sharp']+.3*((u['plane'] or 0)+(v['plane'] or 0))))
    receipt=dict(v003_new03_local=local,command=['bash '+str(RUN.relative_to(RUN.parents[1]))+'/run.sh '+c for c in ('003','004')],
                 exit_codes=[0,0],summary=summary)
    (RUN/'evidence/summary.json').write_text(json.dumps(receipt,indent=2)+'\n')

if __name__=='__main__':
    main()
