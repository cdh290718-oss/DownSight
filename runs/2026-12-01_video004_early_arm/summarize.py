"""Collect concise candidate, gate and mesh evidence from local run outputs."""
from pathlib import Path
import json
import math
import shutil
from hashlib import sha256

RUN=Path(__file__).resolve().parent
OUT=RUN.parents[1]/'outputs/video004_early_arm'


def read(name):
    return json.loads((OUT/name).read_text())


def write(name,data):
    (RUN/'evidence'/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def asset(name,expected,source=None):
    src=OUT/(source or name)
    assert sha256(src.read_bytes()).hexdigest()==expected
    shutil.copyfile(src,RUN/'assets'/name)


def aggregate(rows):
    weight=sum(r['weight'] for r in rows)
    return dict(plane_deg=sum((r['plane'] or 0)*r['weight'] for r in rows)/weight,
                body_px=math.sqrt(sum(r['pixels']['sum_sq_px'] for r in rows)/sum(r['pixels']['n'] for r in rows)),
                **{k:sum(r[k] for r in rows) for k in ('count','deep','sharp')})


def main():
    early=read('evaluation.json')
    hand=read('hands.json')['cases']
    cases={}
    values={n:[] for n in ('original','control','hinge','hand_original','hand_selected')}
    for key,e in early['cases'].items():
        polish=read(key+'_polish.json')
        transfer=read(key+'_transfer.json')
        record=dict(original=e['metrics']['original'],observations=e['observations'],modes=transfer['modes'],
                    body_whole=transfer['whole_mesh'],hand=hand[key],obj_sha256=transfer['obj_sha256'])
        for mode in ('control','hinge'):
            item=record['modes'][mode]
            values[mode].append(item['metrics'])
            record[mode+'_checkpoints']={k:v for k,v in e['metrics'].items() if k.startswith(mode)}
            record[mode+'_polish']=polish['modes'][mode]
        values['original'].append(record['original'])
        values['hand_original'].append(hand[key]['variants']['D v3'])
        values['hand_selected'].append(hand[key]['variants']['Early hinge'])
        cases[key]=record
        asset(key+'_verified.jpg',transfer['image_sha256'])
    aggregate_metrics={k:aggregate(v) for k,v in values.items()}
    hand_total={k:{label:sum(r['variants'][k]['whole_mesh'][label] for r in hand.values())
                        for label in ('total','hand_internal','hand_external')} for k in ('D v3','Early hinge')}
    summary=dict(aggregate=aggregate_metrics,after_wilor_whole_mesh=hand_total,
                 changed=[k for k,c in cases.items() if c['modes']['hinge']['chosen']!='original'],
                 observations=sum(o['weight']>0 for c in cases.values() for o in c['observations']),
                 palm_max_deg=max(a for c in hand.values() for a in c['wilor_palm_change_deg'].values()),
                 fit=early['fit'])
    final_sets=[[],[]]
    final_whole={k:0 for k in ('total','hand_internal','hand_external')}
    adopted=[]
    for key in cases:
        d=read(key+'_forearm.json')
        idx=d['selected']
        candidate=d['trials'][idx] if idx is not None else None
        chosen=candidate['hand'] if candidate else d['hand_base']
        final_sets[0].append(d['hand_base'])
        final_sets[1].append(chosen)
        counts=candidate['whole_mesh'] if candidate else d['whole_mesh_base']
        for metric in final_whole:
            final_whole[metric]+=counts[metric]
        if candidate:
            adopted.append(key)
            asset(key+'_twist_wilor.jpg',d['picture_sha256'])
        cases[key]['twist_test']=dict(picked=idx, candidates=len(d['trials']),selected_trial=candidate,
                whole_mesh=counts,base_whole=d['whole_mesh_base'],base=d['hand_base'],
                eligible=sum(r['passes'] for r in d['trials']),palm_change_deg=d.get('palm_change_deg',{}),
                obj_sha256=d.get('obj_sha256'))
    summary['twist_adopted']=adopted
    summary['twist_aggregate']={k:aggregate(v) for k,v in zip(('original','final'),final_sets)}
    summary['twist_mesh']=final_whole
    write('summary.json',summary)
    for key,c in cases.items():
        write(key+'.json',c)
    inspect=read('ninth.json')
    asset('v004_09_shoulders.jpg',inspect['image_sha256'])
    follow=read('v004_09_forearm.json')
    if follow['selected'] is not None:
        asset('v004_09_twist_zoom.jpg',follow['zoom_sha256'])
        asset('v004_09_twist_wilor.jpg',follow['picture_sha256'])
        name='v004_09_twist_mesh.jpg'
        asset(name,follow['projection']['mesh_projection']['sha256'],'assets/'+name)
    write('ninth.json',dict(inspection=inspect,anatomical_twist=follow,
                            equal_budget_control=read('v004_09_control_forearm.json')))
    print(summary['aggregate'],summary['after_wilor_whole_mesh'],summary['changed'],summary['palm_max_deg'])


if __name__=='__main__':
    main()
