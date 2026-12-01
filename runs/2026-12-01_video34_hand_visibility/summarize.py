"""Record conservative visual review of the selected camera for each hand."""
from collections import Counter
from pathlib import Path

from egosmplx_pipeline.io import read,sha,write

RUN=Path(__file__).resolve().parent
SOURCE=RUN.parent/'2026-11-29_video34_dv3_wrist_gated/evidence/hands.json'
# Full = palm and fingertips appear within frame and can be distinguished.
# Partial = clearly beyond frame. Uncertain = fingertip overlaps, object or insufficient detail.
REVIEW={
'v003_01':('full','partial'),'v003_02':('full','partial'),
'v003_03':('partial','partial'),'v003_04':('full','full'),
'v003_05':('uncertain','partial'),'v003_06':('full','partial'),
'v003_07':('uncertain','uncertain'),'v003_08':('full','full'),
'v003_09':('uncertain','uncertain'),'v003_10':('full','uncertain'),
'v004_01':('full','uncertain'),'v004_02':('full','partial'),
'v004_03':('full','full'),'v004_04':('partial','partial'),
'v004_05':('full','partial'),'v004_06':('partial','partial'),
'v004_07':('partial','partial'),'v004_08':('full','full'),
'v004_09':('uncertain','uncertain'),'v004_10':('full','full')
}

def main():
    data=read(SOURCE)
    records={}
    for key,states in REVIEW.items():
        records[key]={}
        for side,state in zip(('left','right'),states):
            x=data['samples'][key][side]
            box=x.get('box',{})
            records[key][side]=dict(status=x['status'],eye=x.get('eye'),confidence=box.get('confidence'),
                  source_view=x.get('input_view'),side_corrected=x.get('side_corrected'),visibility=state,
                  interpretation='selected camera' if x['status']=='WiLoR' else 'both cameras reviewed')
    summary={}
    for clip in ('003','004','all'):
        rows=[v for k,d in records.items() if clip=='all' or k[1:4]==clip for v in d.values()]
        used=[v for v in rows if v['status']=='WiLoR']
        summary[clip]=dict(hands=len(rows),wilor=len(used),fallback=len(rows)-len(used),
                           wilor_visibility=dict(Counter(x['visibility'] for x in used)),
                           all_visibility=dict(Counter(x['visibility'] for x in rows)))
    write(RUN/'evidence/results.json',dict(source_sha256=sha(SOURCE),criteria='Conservative manual visual review of original camera images. For selected WiLoR use selected camera; for fallback inspect both cameras. Full means the palm and all fingertips are distinguishable and in frame. Uncertain covers overlap or indistinct details.',cases=records,summary=summary,exit_status=0))

if __name__=='__main__':
    main()
