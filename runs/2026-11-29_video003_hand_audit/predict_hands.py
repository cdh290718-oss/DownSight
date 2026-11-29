"""Check the two recorded views and a virtual perspective view centred on each wrist."""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from egosmplx_pipeline import wilor_predict as wilor

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT/'outputs/video003_hand_audit_20261129'
PRIOR = RUN.parent/'2026-11-29_video003_midshoulder_native_wilor'
ARCH = ROOT/'outputs/video003_midshoulder_native_wilor_20261129'
CAL = RUN.parent/'2026-11-25_realvideo4_dv3'
sys.path.insert(0,str(CAL))
from fileset import SIDES, cameras, read, sha, write
from calibrate import projection

KEYS = ('v003_02','v003_06','v003_07')


def perspective(image, cam, K, size, rotation):
    width,height = size
    y,x = np.indices((height,width))
    directions = np.stack([x,y,np.ones_like(x)],axis=-1).reshape(-1,3) @ np.linalg.inv(K).T
    uv = projection(directions @ rotation.T,cam).reshape(height,width,2).astype('f')
    return cv2.remap(image,uv,None,cv2.INTER_LINEAR)


def unit(v):
    return v/np.linalg.norm(v)


def model_views(image, cam, rectification, anchors):
    yield 'global', perspective(image,cam,np.array(rectification['K']),rectification['size'],np.eye(3)), np.eye(3)
    for side, anchor in anchors.items():
        wrist, elbow = [np.asarray(anchor[k]) for k in ('wrist','elbow')]
        focus = wrist+.055*unit(wrist-elbow)
        z = unit(focus)
        x = unit(np.cross([0.,1.,0.],z))
        y = np.cross(z,x)
        rotation = np.column_stack([x,y,z])
        focal = 256*np.linalg.norm(focus)/.21
        K = np.array([[focal,0,255.5],[0,focal,255.5],[0,0,1]])
        yield side,perspective(image,cam,K,(512,512),rotation),rotation


def main():
    cv2.setNumThreads(1)
    cfg = read(ROOT/'configs/pipeline.head01.developer.json')
    paths=cfg['paths']
    weights = {key:sha(Path(paths[field])) for key,field in
               (('wilor','wilor_checkpoint'), ('detector','wilor_detector'))}
    assert all(cfg['checkpoint_sha256'][key] == val for key,val in weights.items())
    model, settings = wilor.load_wilor(paths['wilor_checkpoint'],paths['wilor_config'])
    model=model.cuda().eval()
    detector=wilor.load_yolo_detector(paths['wilor_detector']).to('cuda')
    anchors=read(OUT/'wrist_seeds.json')
    inputs=read(PRIOR/'evidence/inputs.json')
    assert [sha(p) for p in cameras()]==inputs['cameras']
    rect=read(RUN.parent/'2026-11-27_vidihand2_wrist/evidence/video.json')
    result={}
    for key in KEYS:
        for e,(eye,cam_path) in enumerate(zip(SIDES,cameras())):
            path=ARCH/'images'/f'{key}_{eye}.png'
            assert sha(path)==inputs['cases'][key]['images'][e]
            photo=cv2.imread(str(path))
            for label,img,rot in model_views(photo,read(cam_path),rect['clip003_'+eye],anchors[key][eye]):
                tag=f'{key}_{eye}_{label}'
                cv2.imwrite(str(OUT/'hands'/f'{tag}.jpg'),img)
                detections=detector(img,conf=.2,verbose=False)[0].boxes
                classes=detections.cls.cpu().numpy().astype(int)
                scores=detections.conf.cpu().numpy()
                boxes=detections.xyxy.cpu().numpy()
                keep=[]
                for cls,side in enumerate(SIDES):
                    inds=np.flatnonzero(classes==cls)
                    if len(inds) and label in ('global',side):
                        keep.append(inds[scores[inds].argmax()])
                result[tag]={}
                if not keep:
                    continue
                data=wilor.ViTDetDataset(settings,img,boxes[keep],classes[keep].astype(float),rescale_factor=2.)
                batch=wilor.recursive_to(next(iter(torch.utils.data.DataLoader(data,batch_size=len(keep)))),'cuda')
                with torch.no_grad():
                    pred=model(batch)
                    params=pred['pred_mano_params']
                    eye_m = torch.eye(3,device='cuda').reshape(1,1,3,3)
                    rest=model.mano(global_orient=eye_m.expand(len(keep),1,3,3), hand_pose=eye_m.expand(len(keep),15,3,3),
                        betas=params['betas'],pose2rot=False).joints[:,:21].cpu().numpy()
                    cam_est = pred['pred_cam'].clone()
                    cam_est[:,1] *= 2*batch['right']-1
                    sizes=batch['img_size'].float()
                    f=settings.EXTRA.FOCAL_LENGTH/settings.MODEL.IMAGE_SIZE*sizes.max()
                    translation=wilor.cam_crop_to_full(cam_est,batch['box_center'].float(),batch['box_size'].float(),sizes,f).cpu().numpy()
                for j,idx in enumerate(keep):
                    side=SIDES[classes[idx]]
                    mirror=np.array([-1.,1,1]) if side=='left' else np.ones(3)
                    name=OUT/'hands'/f'{tag}_{side}.npz'
                    joints=pred['pred_keypoints_3d'][j].cpu().numpy()*mirror
                    vertices=pred['pred_vertices'][j].cpu().numpy()*mirror
                    with name.open('xb') as stream:
                        np.savez_compressed(stream,rest=rest[j]*mirror, hand_pose=params['hand_pose'][j].cpu().numpy(),
                            global_orient=params['global_orient'][j].cpu().numpy(),camera_rotation=rot,
                            native_vertices=vertices, native_joints=joints,faces=model.mano.faces,
                            native_uv=wilor.project(vertices,translation[j],float(f),sizes[j].cpu().numpy()))
                    result[tag][side]=dict(confidence=float(scores[idx]),box=boxes[idx].tolist(),sha256=sha(name))
                print(tag,{k:round(v['confidence'],3) for k,v in result[tag].items()},flush=True)
    write(RUN/'evidence/prediction.json',dict(views=result,weights=weights,exit_status=0))


if __name__=='__main__':
    main()
