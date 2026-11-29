"""Compare the same hand meshes against both recorded views, in native pixels."""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[1]
OUT=ROOT/'outputs/video004_wrist_photo_comparison_20261129'
GATED=RUN.parent/'2026-11-29_video34_dv3_wrist_gated'
sys.path.insert(0,str(GATED))
import render_results as gate
sys.path.insert(0,str(RUN.parent/'2026-11-23_floor24_intersections'))
from inspect_obj import groups

src=gate.src
SIDES=gate.SIDES
read,sha,write=gate.read,gate.sha,gate.write
KEYS=('v004_07','v004_09')
TITLES=('D v3','WiLoR fingers / D v3 wrist','Published WiLoR','Rigid WiLoR hand')


def silhouette(shape,uv,faces):
    points=np.rint(uv).clip(-65535,65535).astype(np.int32)
    mask=np.zeros(shape,np.uint8)
    for face in points[faces]:
        cv2.fillConvexPoly(mask,face,255)
    return mask


def tile(photo,mask,center,title):
    img=photo.copy()
    if mask is not None:
        k=mask!=0
        img[k]=(.78*img[k]+.22*np.array([33,166,248])).astype('uint8')
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img,contours,-1,(30,133,250),1,cv2.LINE_AA)
    border=140
    buf=cv2.copyMakeBorder(img,border,border,border,border,cv2.BORDER_CONSTANT,value=(74,74,74))
    im=cv2.getRectSubPix(buf,(234,184),tuple(center+border))
    im=cv2.resize(im,(304,239),interpolation=cv2.INTER_LINEAR)
    im=cv2.copyMakeBorder(im,28,0,0,0,cv2.BORDER_CONSTANT,value=(27,28,28))
    cv2.putText(im,title,(8,19),cv2.FONT_HERSHEY_SIMPLEX,.53,(248,248,248),1,cv2.LINE_AA)
    return im


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    poses,_=gate.inputs()
    inputs=read(GATED/'evidence/inputs.json')
    prior=read(GATED/'evidence/results.json')['cases']
    observations=read(GATED/'evidence/hands.json')['samples']
    model,Camera=src.v3.ref.common.setup_model()
    layer=model.layer['neutral'].eval()
    cameras=[Camera(path) for path in gate.cameras()]
    faces=np.asarray(model.face,np.int32)
    labels=groups(layer,faces)
    means=layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral=np.zeros((53,3),np.float32)
    neutral[23:]=-means
    _,j_rest=src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    src.OUT=gate.OUT
    records={}
    for key in KEYS:
        c=poses[key]
        body,pack,transforms=c['body'],c['pack'],c['views']
        world=[src.mat(body[21])@src.mat(pack['global0'])]
        for j in range(1,22):
            world.append(world[int(layer.parents[j])]@src.mat(body[j-1]))
        pose,_=src.attach(body,layer,means,j_rest,transforms,
            gate.receipts_for_attachment(key,observations[key]),key,world)
        before,joint=src.mesh(layer,body,pack)
        final,fitted_joint=src.mesh(layer,pose,pack)
        assert np.max(np.abs(joint[:22]-fitted_joint[:22]))<1e-6
        archive=prior[key]['obj']
        path=gate.OUT/'export'/archive['name']
        assert sha(path)==archive['sha256']
        actual,topology=src.load_obj(path)
        assert np.array_equal(faces,topology) and np.max(np.abs(actual-final))<1e-8
        digits=body.copy()
        digits[23:]=pose[23:]
        fingers,_=src.mesh(layer,digits,pack)
        photos=[]
        for i,eye in enumerate(SIDES):
            image=gate.OUT/'images'/f'{key}_{eye}.png'
            assert sha(image)==inputs['cases'][key]['images'][i]
            photos.append(cv2.imread(str(image)))
        for i,side in enumerate(SIDES):
            local_faces=faces[labels==side[0].upper()+'_hand']
            indices,remap=np.unique(local_faces,return_inverse=True)
            local_faces=remap.reshape(local_faces.shape)
            w=20+i
            wrist=joint[w]
            world_final=world[int(layer.parents[w])]@src.mat(pose[w-1])
            relative=world_final@world[w].T
            rigid=(fingers[indices]-wrist)@relative.T+wrist
            hand_meshes=(before[indices],fingers[indices],actual[indices],rigid)
            rows=[]
            checks={}
            for n,(t,cam,photo) in enumerate(zip(transforms,cameras,photos)):
                def project(v):
                    return cam.world2camera(v@t[:3,:3].T+t[:3,3])
                uv=project(wrist[None])[0]
                center=uv+np.array([-30. if side=='right' else 18.,-36.])
                bounded=np.clip(center,[0.,0.],[photo.shape[1]-1.,photo.shape[0]-1.])
                row=[tile(photo,None,bounded,f'cam{n+3} photo')]
                mask_set={}
                for title,v in zip(TITLES,hand_meshes):
                    mask=silhouette(photo.shape[:2],project(v),local_faces)
                    mask_set[title]=mask
                    row.append(tile(photo,mask,bounded,title))
                rows.append(np.hstack(row))
                checks[f'cam{n+3}']=dict(wrist_pixel=uv.tolist(),crop_center=bounded.tolist(),
                    silhouette_pixels={name:int((mask!=0).sum()) for name,mask in mask_set.items()})
            panel=OUT/f'{key}_{side}_comparison.jpg'
            assert cv2.imwrite(str(panel),np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,94])
            records[f'{key}_{side}']=dict(original_obj_sha256=archive['sha256'],views=checks,
                local_comparison_sha256=sha(panel), source=observations[key][side]['status'])
            print(key,side,checks,flush=True)
    write(RUN/'evidence/comparison.json',dict(cases=records,exit_status=0))


if __name__=='__main__':
    main()
