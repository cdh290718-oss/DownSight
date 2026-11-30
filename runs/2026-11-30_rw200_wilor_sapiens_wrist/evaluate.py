"""Rescore archived monocular wrist observations against the same official reference."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[1]
sys.path.insert(0,str(RUN.parent/'2026-11-25_realvideo4_dv3'))
from calibrate import projection,rays

EYES=('left','right')
RW_RUN=RUN.parent/'2026-11-23_stereo_wrist_candidates'
W_RUN=RUN.parent/'2026-11-27_validation200_v5'
W_OUT=ROOT/'outputs/validation200_v5_20261127/poses'
OUT=ROOT/'outputs/stereo_wrist_candidates_20261123'


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(rows,unit):
    valid=[r for r in rows if r['wilor'][unit] is not None and r['rw'][unit] is not None]
    if not valid:
        return dict(n=0)
    a=np.array([r['rw'][unit] for r in valid])
    b=np.array([r['wilor'][unit] for r in valid])
    def stats(x):
        return dict(rmse=float(np.sqrt((x*x).mean())),median=float(np.median(x)),
            p90=float(np.percentile(x,90)),max=float(x.max()))
    return dict(n=len(valid),rw=stats(a),wilor=stats(b),wilor_better=int((b<a).sum()))


def ray_from_raw(uv,cam):
    a=cam['input_adapter']
    xy=np.asarray(uv)*a['scale']+a['offset']
    direction=rays(xy[None],cam)[0]
    return direction/np.linalg.norm(direction)


def triangulate(points,cameras,transform,target):
    if any(x is None for x in points):
        return dict(error_mm=None,positive=False,valid=False)
    left,right=[ray_from_raw(uv,cam) for uv,cam in zip(points,cameras)]
    R,t=transform[:3,:3],transform[:3,3]
    right=R.T@right
    center=-R.T@t
    matrix=np.column_stack((left,-right))
    depth,_,rank,_=np.linalg.lstsq(matrix,center,rcond=None)
    if rank<2:
        return dict(error_mm=None,positive=False,valid=False)
    p,q=depth[0]*left,center+depth[1]*right
    error=float(1000*np.linalg.norm((p+q)/2-target))
    condition=float(np.linalg.cond(matrix))
    positive=bool((depth>0).all())
    return dict(error_mm=error,positive=positive,valid=positive and condition<150,
        condition=condition,ray_gap_mm=float(1000*np.linalg.norm(p-q)),depth_m=depth.tolist())


def main():
    split=load(RW_RUN/'evidence/splits.json')['hashes']
    manifest=ROOT/'outputs/rw_a20000_dataset_20261117/validation.json'
    pred_path=ROOT/'outputs/rw_a20000_evaluation_20261117/rw20000_validation_predictions.json'
    truth_path=OUT/'validation_truth.json'
    prepared=OUT/'validation_fit/prepared.json'
    assert sha(manifest)==split['validation_manifest'] and sha(pred_path)==split['predictions']
    assert sha(prepared)==split['validation_prepared']
    assert sha(truth_path)==load(RW_RUN/'evidence/validation_results.json')['reference_sha256']
    w_path=W_RUN/'evidence/predictions.json'
    wilor=load(w_path)
    rp={p['id']:p for p in load(pred_path)}
    frames=defaultdict(dict)
    for row in load(manifest)['records']:
        assert rp[row['id']]['image_sha256']==row['image_sha256']
        frames[row['pair_id']][row['view']]=row
    tr={row['pair']:row for row in load(prepared)['items']}
    truth=load(truth_path)
    m=load(RUN.parent/'2026-11-16_sapiens-unrealego-audit/evidence/audit.json')['joint_mapping']
    wrist={side:next(x for x in m if x['name']==side+'_wrist') for side in EYES}
    cfg=load(RUN.parent/'2026-11-18_rw_frozen200_golden_d/evidence/preparation.json')
    cam_paths=[ROOT/'outputs/rw_frozen200_golden_d_20261118'/f'camera_{e}.json' for e in EYES]
    assert [sha(p) for p in cam_paths]==[c['local_sha256'] for c in cfg['cameras']]
    cams=list(map(load,cam_paths))
    K=np.asarray(load(RUN.parent/'2026-11-27_vidihand2_wrist/evidence/video.json')['clip003_left']['K'])
    Ki=np.linalg.inv(K)
    assert len(frames)==200 and len(wilor)==400
    pixels=[]
    metric=[]
    expected_boxes=0
    for i,tag in enumerate(sorted(frames),1):
        key=f'val{i:03d}'
        pair=frames[tag]
        assert all(r['subject']==truth[key]['subject'] for r in pair.values())
        views=tr[key]['inputs']['views']
        T=np.asarray(views['right']['camera']['left_to_view'])
        assert np.allclose(views['left']['camera']['left_to_view'],np.eye(4))
        for side,spec in wrist.items():
            sid=spec['sapiens308_id']
            j=spec['rw_index']
            baseline=next(p for p in tr[key]['points'] if p['name']==spec['rw_name'])
            input_2d=[]
            for e,eye in enumerate(EYES):
                r=pair[eye]
                rec=wilor[f'{key}_{eye}']
                cam=cams[e]
                ad=cam['input_adapter']
                rw=np.asarray(rp[r['id']]['xy'][sid])
                assert np.allclose(rw*ad['scale']+ad['offset'],baseline['xy'][e],rtol=0,atol=1e-7)
                ref=np.asarray(r['keypoints308_xy'][sid])
                w=None
                if side in rec['sha256']:
                    file=W_OUT/f'wilor_{key}_{eye}_{side}.npz'
                    assert sha(file)==rec['sha256'][side]
                    expected_boxes+=1
                    with np.load(file) as a:
                        assert np.allclose(a['K'],K)
                        wrist_uv=a['uv'][0]
                    v=projection((np.r_[wrist_uv,1.]@Ki.T)[None],cam)[0]
                    w=(v-ad['offset'])/ad['scale']
                    assert np.isfinite(w).all()
                valid=bool(r['keypoints308_supervision_mask'][sid])
                assert valid==baseline['valid'][e]
                if valid:
                    assert np.isfinite(ref).all() and np.isfinite(rw).all()
                    pixels.append(dict(pair=key,subject=r['subject'],side=side,eye=eye,
                        rw=dict(error_px=float(np.linalg.norm(rw-ref))),
                        wilor=dict(error_px=float(np.linalg.norm(w-ref)) if w is not None else None,
                                   output_inside=bool(((w>=0)&(w<872)).all()) if w is not None else None)))
                input_2d.append((valid,rw,w))
            if all(x[0] for x in input_2d):
                target=np.asarray(truth[key]['gt'][j])
                metric.append(dict(pair=key,subject=truth[key]['subject'],side=side,
                    rw=triangulate([x[1] for x in input_2d],cams,T,target),
                    wilor=triangulate([x[2] for x in input_2d],cams,T,target)))
    in_frame=[r for r in pixels if r['wilor']['output_inside']]
    valid_stereo=[r for r in metric if all(r[s]['valid'] for s in ('rw','wilor'))]
    data=dict(pair_count=len(frames),wilor_all_outputs=expected_boxes,
        pixel=dict(eligible=len(pixels),detected=sum(r['wilor']['error_px'] is not None for r in pixels),
            matched=measure(pixels,'error_px'),matched_predictions_inside=measure(in_frame,'error_px'),
            subjects={s:measure([r for r in pixels if r['subject']==s],'error_px')
                      for s in sorted({r['subject'] for r in pixels})}),
        stereo=dict(eligible=len(metric),rw_valid=sum(r['rw']['valid'] for r in metric),
            wilor_valid=sum(r['wilor']['valid'] for r in metric),
            matched_without_screening=measure(metric,'error_mm'),matched_positive_condition150=measure(valid_stereo,'error_mm')),
        rows_2d=pixels,rows_3d=metric,assets_sha256=dict(manifest=sha(manifest),predictions=sha(pred_path),
            wilor_receipts=sha(w_path),prepared=sha(prepared),truth=sha(truth_path),cameras=[sha(p) for p in cam_paths]),
        command=f'python -B {RUN.relative_to(ROOT)}/evaluate.py',exit_status=0)
    (RUN/'evidence/results.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:data[k] for k in ('pixel','stereo')},indent=2))


if __name__=='__main__':
    main()
