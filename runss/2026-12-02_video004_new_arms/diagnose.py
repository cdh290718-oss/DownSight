"""Count where the frozen selector dropped candidates without changing its choices."""
from collections import Counter

import numpy as np
from paths_local import OUT, RUN, SIDES, read, write
from arm_job import forearm  # Loads the frozen selector and its dependencies.
SHAPE_SLACK, SLACK, elbow_model = forearm.SHAPE_SLACK, forearm.SLACK, forearm.elbow_model

def flags(v, base):
    reasons=set()
    for k,slack in SLACK.items():
        if v['pixels'][k]>base['pixels'][k]+slack:
            reasons.add(k)
    for s in SIDES:
        a,b=v['sides'][s],base['sides'][s]
        angle=v['elbow'][s]
        old=base['elbow'][s]['hinge_to_stereo_plane_deg']
        if old is not None and angle['hinge_to_stereo_plane_deg']>old+3:
            reasons.add('plane')
        if not elbow_model.legal(np.array([angle[k] for k in ('flexion_deg','side_bend_deg','twist_deg')])):
            reasons.add('elbow_range')
        for k in ('count','deep_count','depth_above_mm','deep_contact_area_mm2','absolute_over45','absolute_over60'):
            if a[k]>b[k]:
                reasons.add(k)
        for k,tol in SHAPE_SLACK.items():
            if k!='new_sharp_edges' and a[k]>b[k]+tol:
                reasons.add(k)
        if a['wrist_local_deg']>max(100,b['wrist_local_deg']+.01):
            reasons.add('wrist_local_deg')
    return reasons

if __name__=='__main__':
    data={}
    scores=read(OUT/'evaluation.json')['cases']
    for key,case in scores.items():
        data[key]={}
        for mode,suffix in [('control','_control'),('hinge','')]:
            result=read(OUT/(key+suffix+'_forearm.json'))
            counts=Counter()
            for trial in result['trials']:
                reasons=flags(trial['body'],result['base'])|flags(trial['hand'],result['hand_base'])
                assert not (reasons and trial['passes'])
                if not reasons and not trial['passes']:
                    reasons.add('body_or_hand_infeasible')
                counts.update(reasons)
            starts=[(k,v) for k,v in case['metrics'].items() if k.startswith(mode+'_')]
            kept=[k for k,v in starts if all(v['pixels'][q]<=result['base']['pixels'][q]+tol for q,tol in SLACK.items())]
            assert len(result['trials'])==len(kept)*6
            full_tests=[t['whole_mesh'] for t in result['trials'] if 'whole_mesh' in t]
            data[key][mode]=dict(starts=len(starts),starts_within_pixel_limits=kept,twists_tested=len(result['trials']),
                local_pass=sum(t['passes'] for t in result['trials']),rejection_counts_nonexclusive=dict(counts),
                full_tests=full_tests,selected=result['selected'])
    write(RUN/'evidence/selection.json',data)
