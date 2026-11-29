"""Associate boxes to D v3 wrists, then infer native WiLoR pose with the assigned side."""
import importlib.util
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from egosmplx_pipeline import wilor_predict as wilor

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[1]
OUT=ROOT/'outputs/video34_dv3_wrist_gated_20261129'
spec=importlib.util.spec_from_file_location('audit_hands',RUN.parent/'2026-11-29_video003_hand_audit/predict_hands.py')
prior=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
SIDES, cameras, read, sha, write = prior.SIDES, prior.cameras, prior.read, prior.sha, prior.write

MIN_MARGIN_PX=12.
MAX_MARGIN_PX=48.
BOX_MARGIN_FRACTION=.15


def views(photo,cam,wide,anchors):
    K=np.array(wide['K'])
    R=np.eye(3)
    yield 'wide',prior.perspective(photo,cam,K,wide['size'],R),K,R
    for side,anchor in anchors.items():
        wrist,elbow=[np.asarray(anchor[k]) for k in ('wrist','elbow')]
        focus=wrist+.055*prior.unit(wrist-elbow)
        z=prior.unit(focus)
        x=prior.unit(np.cross([0.,1.,0.],z))
        R=np.column_stack([x,np.cross(z,x),z])
        focal=256*np.linalg.norm(focus)/.21
        K=np.array([[focal,0,255.5],[0,focal,255.5],[0,0,1]])
        yield side,prior.perspective(photo,cam,K,(512,512),R),K,R


def locate(box, projected, source):
    lo,hi=box.reshape(2,2)
    margin=float(np.clip(BOX_MARGIN_FRACTION*np.linalg.norm(hi-lo),MIN_MARGIN_PX,MAX_MARGIN_PX))
    gap=np.linalg.norm(np.maximum(np.maximum(lo-projected,projected-hi),0),axis=1)
    matches=[side for side,d in zip(SIDES,gap) if d<=margin]
    if len(matches)>1:
        status='ambiguous wrists'
        side=None
    elif not matches:
        status='far from wrists'
        side=None
    elif source!='wide' and matches[0]!=source:
        status='other wrist in local view'
        side=None
    else:
        status='matched'
        side=matches[0]
    return side,dict(status=status, wrist_gaps_px=gap.tolist(), margin_px=margin, side=side)


def main():
    cv2.setNumThreads(1)
    cfg=read(ROOT/'configs/pipeline.head01.developer.json')
    paths=cfg['paths']
    weights={k:sha(Path(paths[v])) for k,v in (('wilor','wilor_checkpoint'),('detector','wilor_detector'))}
    assert all(cfg['checkpoint_sha256'][k]==v for k,v in weights.items())
    model,settings=wilor.load_wilor(paths['wilor_checkpoint'],paths['wilor_config'])
    model=model.cuda().eval()
    detector=wilor.load_yolo_detector(paths['wilor_detector']).to('cuda')
    inputs=read(RUN/'evidence/inputs.json')
    anchors=read(OUT/'wrist_seeds.json')
    assert sha(OUT/'wrist_seeds.json')==read(RUN/'evidence/wrists.json')['seeds_sha256']
    assert [sha(p) for p in cameras()]==inputs['cameras']
    calibrations=list(map(read,cameras()))
    rect=read(RUN.parent/'2026-11-27_vidihand2_wrist/evidence/video.json')
    observations={}
    selected={}
    for key,stereo in anchors.items():
        boxes_by_eye={}
        proposals={side:[] for side in SIDES}
        for i,(eye,cam) in enumerate(zip(SIDES,calibrations)):
            path=OUT/'images'/f'{key}_{eye}.png'
            assert sha(path)==inputs['cases'][key]['images'][i]
            photo=cv2.imread(str(path))
            wrists=np.array([stereo[eye][s]['wrist'] for s in SIDES])
            view_records={}
            for source,img,K,R in views(photo,cam,rect['clip003_'+eye],stereo[eye]):
                xyz=wrists@R@K.T
                projected=np.full((2,2),1e6)
                valid=xyz[:,2]>1e-6
                projected[valid]=xyz[valid,:2]/xyz[valid,2:]
                boxes=detector(img,conf=.20,verbose=False)[0].boxes
                raw=boxes.xyxy.cpu().numpy()
                scores=boxes.conf.cpu().numpy()
                classes=boxes.cls.cpu().numpy().astype(int)
                detections=[]
                for bbox,confidence,hand_class in zip(raw,scores,classes):
                    side,check=locate(bbox,projected,source)
                    record=dict(box=bbox.tolist(), confidence=float(confidence), detector_side=SIDES[hand_class], **check)
                    detections.append(record)
                    if side is not None:
                        proposals[side].append((source!='wide', record['confidence'], eye, source, img, R, record))
                view_records[source]=dict(wrists_xy=projected.tolist(), detections=detections)
            boxes_by_eye[eye]=view_records
        selected[key]={}
        for side,opts in proposals.items():
            if not opts:
                selected[key][side]=dict(status='D v3', reason='no unambiguous wrist-matched WiLoR box')
                continue
            _,_,eye,source,img,R,record=max(opts,key=lambda v:v[:2])
            batch=next(iter(torch.utils.data.DataLoader(wilor.ViTDetDataset(
                settings,img,np.array([record['box']],dtype=np.float32),
                np.array([SIDES.index(side)],dtype=np.float32),rescale_factor=2.),batch_size=1)))
            with torch.no_grad():
                params=model(wilor.recursive_to(batch,'cuda'))['pred_mano_params']
                ident=torch.eye(3,device='cuda').reshape(1,1,3,3)
                rest=model.mano(global_orient=ident,hand_pose=ident.expand(1,15,3,3),betas=params['betas'],
                                pose2rot=False).joints[0,:21].cpu().numpy()
            mirror=np.diag([-1.,1.,1.]) if side=='left' else np.eye(3)
            orient=params['global_orient'][0].cpu().numpy().reshape(3,3)
            hand=params['hand_pose'][0].cpu().numpy()
            assert np.isfinite(hand).all() and np.isfinite(orient).all()
            # The downstream transfer handles side mirroring in the physical eye camera.
            physical=mirror @ R @ mirror @ orient
            file=OUT/'hands'/f'{key}_{eye}_{side}.npz'
            with file.open('xb') as f:
                np.savez_compressed(f,rest=rest*mirror.diagonal(),global_orient=physical,hand_pose=hand)
            selected[key][side]=dict(status='WiLoR',eye=eye,input_view=source,sha256=sha(file),
                side_corrected=record['detector_side']!=side,box=record)
        observations[key]=boxes_by_eye
        print(key, {s:(v['eye'],v['input_view'],v['side_corrected']) if v['status']=='WiLoR' else 'D v3'
                   for s,v in selected[key].items()},flush=True)
    write(RUN/'evidence/hands.json',dict(samples=selected,observations=observations,weights=weights,
        margin_px=[MIN_MARGIN_PX,MAX_MARGIN_PX], margin_fraction=BOX_MARGIN_FRACTION,
        detector_threshold=.2, exit_status=0))


if __name__=='__main__':
    main()
