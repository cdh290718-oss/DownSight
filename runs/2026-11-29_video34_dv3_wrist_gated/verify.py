"""Verify native hand selection, flagged detections and the released panels and archives."""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import math

import cv2
import numpy as np

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[1]
OUT=ROOT/'outputs/video34_dv3_wrist_gated_20261129'


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def overlap(a,b):
    lo=np.maximum(a[:2],b[:2])
    hi=np.minimum(a[2:],b[2:])
    union=np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])
    area=np.prod(np.maximum(hi-lo,0.))
    return float(area/(union-area))


def main():
    audit=load(RUN.parent/'2026-11-29_video003_hand_audit/evidence/audit.json')['hands']
    pred=load(RUN/'evidence/hands.json')
    checks=[]
    for key,eye,side,expected in (
            ('v003_02','left','right','matched'),
            ('v003_06','left','right','far from wrists'),
            ('v003_07','right','left','far from wrists')):
        before=audit[f'{key}_{side}']['candidates'][f'{eye}_global']
        current=pred['observations'][key][eye]['wide']['detections']
        match=max(current,key=lambda b:overlap(np.array(b['box']),np.array(before['box'])))
        iou=overlap(np.array(match['box']),np.array(before['box']))
        assert iou>.95 and match['detector_side']==side and match['status']==expected
        assert match['side']==('left' if key=='v003_02' else None)
        checks.append(dict(pair=key,eye=eye,reread_box_iou=iou,detection=match,
                           selected_for_original_side=pred['samples'][key][side]))
    d=load(RUN/'evidence/results.json')
    counts=Counter()
    for key,case in d['cases'].items():
        assert case['joint_drift_mm']<.001 and case['hands']==pred['samples'][key]
        opts={side:[] for side in ('left','right')}
        for eye,views in pred['observations'][key].items():
            for name,view in views.items():
                for b in view['detections']:
                    counts[b['status']]+=1
                    if b['status']=='matched':
                        assert b['side'] is not None and sum(g<=b['margin_px'] for g in b['wrist_gaps_px'])==1
                        assert name=='wide' or name==b['side']
                        opts[b['side']].append((eye,name,b))
        for side,r in case['hands'].items():
            if r['status']=='D v3':
                assert not opts[side]
            else:
                assert (r['eye'],r['input_view'],r['box']) in opts[side]
        assert case['observation_count']==sum(v['count'] for v in case['views'].values())
        sq=sum(math.dist(p['detection'],p['projection'])**2 for v in case['views'].values()
               for p in v['points'] if p['valid'])
        assert abs(sq-case['sum_squared_px'])<1e-9
        assert abs(math.sqrt(sq/case['observation_count'])-case['rmse_px'])<1e-10
        for t in ('obj','hands'):
            path=RUN/'assets'/f'{key}_{t}.jpg'
            meta=case['rendered']['body' if t=='obj' else t]
            assert digest(path)==meta['sha256']
            im=cv2.imread(str(path))
            assert im is not None and im.shape[:2]==(meta['height'],meta['width'])
    for clip,result in d['summary'].items():
        cases=[c for k,c in d['cases'].items() if k[1:4]==clip]
        assert len(cases)==10
        assert digest(RUN/'assets'/f'video{clip}_overview.jpg')==result['overview']['sha256']
        n=sum(c['observation_count'] for c in cases)
        squared=sum(c['sum_squared_px'] for c in cases)
        assert n==result['observation_count'] and abs(math.sqrt(squared/n)-result['rmse_px'])<1e-10
        archive=OUT/result['archive']
        assert digest(archive)==result['archive_sha256']
        with ZipFile(archive) as z:
            assert len(z.namelist())==10 and z.testzip() is None
            assert all(hashlib.sha256(z.read(c['obj']['name'])).hexdigest()==c['obj']['sha256'] for c in cases)
    prev=ROOT/'outputs/video003_midshoulder_native_wilor_20261129/fit/0/selected.npz'
    with np.load(prev) as a,np.load(OUT/'fit/0/selected.npz') as b:
        assert set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k]) for k in a.files)
    (RUN/'evidence/verification.json').write_text(json.dumps(dict(
        failures_rechecked=checks,boxes_by_status=counts,total_poses=len(d['cases']),
        clip003_body_exact_replay=True,exit_status=0),indent=2)+'\n')
    print('verified 20 OBJ files, both archives, scoring and prior error boxes',flush=True)


if __name__=='__main__':
    main()
