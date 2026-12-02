"""Verify both replays and export the equal-axis forearm comparison."""
import hashlib
import json
from pathlib import Path

RUN=Path(__file__).resolve().parent
OUT=RUN.parents[1]/'outputs/arm_fold_tolerance'

def read(p):
    return json.loads(p.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    rows=[]
    for clip in ('003','004'):
        assert int((OUT/(clip+'.status')).read_text())==0
        results=read(RUN/'evidence'/f'video{clip}.json')
        old=read(RUN.parent/f'2026-12-02_video{clip}_new_arms/evidence/results.json')
        assert set(results['cases'])==set(old['cases']) and len(old['cases'])==4
        for key,c in results['cases'].items():
            data=c['hinge']
            assert old['cases'][key]['hinge']['final']==data['old']['metrics']
            changed=data['new']['index']!=data['old']['index']
            if changed:
                for k in ('mesh_projection','full_render'):
                    ref=data['render'][k]
                    assert sha(RUN/'assets'/ref['name'])==ref['sha256']
            else:
                assert data['obj_sha256']==old['cases'][key]['obj_sha256']
            rows.append(dict(pair=key,changed=changed,strict=data['old']['index'],relaxed=data['new']['index']))
    exemplar=read(RUN.parent/'2026-12-02_video003_new_arms/evidence/rejected_example.json')
    replay=read(OUT/'003/v003_new03_forearm.json')
    comparisons=[]
    for i,t in enumerate(replay['trials']):
        if t['start']==exemplar['start']:
            h=t['hand']
            comparisons.append(dict(index=i,twist=t['target_twist'],right_axis_deg=h['elbow']['right']['hinge_to_stereo_plane_deg'],
                right_wrist_rotation_deg=h['sides']['right']['wrist_local_deg'],shoulder_intersections=h['count']))
    assert len(comparisons)==6 and len({x['right_axis_deg'] for x in comparisons})==1
    record=dict(baseline='437941a8b667d7c4a4ed737c0889fcd59a3a2b30',examples=rows,
        equal_axis_same_start=comparisons,source_trial_sha256=sha(OUT/'003/v003_new03_forearm.json'),
        commands=[dict(command=f'bash runss/{RUN.name}/run.sh {s}',cwd='repository root',exit_status=0) for s in ('003','004')],
        exit_status=0)
    (RUN/'evidence/verification.json').write_text(json.dumps(record,indent=2)+'\n')

if __name__=='__main__':
    main()
