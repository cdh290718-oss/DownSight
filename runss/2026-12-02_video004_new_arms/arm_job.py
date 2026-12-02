"""Bind the published early-arm experiment to the separately prepared frames."""
import os
import sys

import cv2
import numpy as np
import torch
from paths_local import ARM, OLD, OUT, RUN, SIDES, cameras, read, sha, write
from body_job import FOLDER, inputs, module

os.environ['DOWNSIGHT_ARM_CLIP']='004'
sys.path.insert(0,str(ARM))
import early_init as early


def baseline():
    rows=read(FOLDER/'prepared.json')['items']
    receipt=read(RUN/'evidence/inputs.json')
    assert sha(FOLDER/'prepared.json')==receipt['prepared'] and sha(FOLDER/'protocol.json')==receipt['protocol']
    return rows,read(FOLDER/'protocol.json'),receipt


# The two archived optimizers and selectors share the same run-specific bindings.
early.OUT,early.SHARD,early.load_baseline=OUT,0,baseline
early.gate.RUN,early.gate.OUT,early.gate.inputs=RUN,OUT,inputs
import measure_early_arm as measure
import forearm
from fit_arms import full_counts, mat, prior, proj
from geometry_terms import cone
aggregate=module('archive_arm_gallery',ARM/'gallery.py').aggregate


def render():
    cases,fit_receipt=inputs()
    src=early.src
    src.OUT=OUT
    proj.RUN=RUN
    model,_=src.v3.ref.common.setup_model()
    layer=model.layer['neutral'].eval()
    faces=np.asarray(model.face,np.int32)
    parts=proj.groups(layer,faces)
    labels=np.zeros(len(faces),np.uint8)
    for i,part in enumerate(('head','L_hand','R_hand'),1):
        labels[parts==part]=i
    means=layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral=np.zeros((53,3),np.float32)
    neutral[23:]=-means
    _,rest_hand=src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    rest=(layer.J_regressor@layer.v_template).numpy().astype(float)
    samples=read(RUN/'evidence/hands.json')['samples']
    observed=read(OUT/'evaluation.json')['cases']
    records={}
    grids={}
    tiles=[]
    for key,c in cases.items():
        body,pack=c['body'],c['pack']
        receipts=early.gate.receipts_for_attachment(key,samples[key])
        world=prior.fk(body,pack,rest,layer.parents.numpy())[1]
        pose,_=src.attach(body,layer,means,rest_hand,c['views'],receipts,key,world)
        original,j0=src.mesh(layer,pose,pack)
        w0=prior.fk(pose,pack,rest,layer.parents.numpy())[1]
        meshes={'D v3 + WiLoR':original}
        data={}
        for mode,suffix in [('control','_control'),('hinge','')]:
            record=read(OUT/(key+suffix+'_forearm.json'))
            idx=record['selected']
            select=None if idx is None else record['trials'][idx]
            final=pose if select is None else np.load(OUT/(key+suffix+'_selected_hand.npy'))
            vertices,joints=src.mesh(layer,final,pack)
            w1=prior.fk(final,pack,rest,layer.parents.numpy())[1]
            expected=record['whole_mesh_base'] if select is None else select['whole_mesh']
            assert expected==full_counts(vertices,faces,parts)
            palm={}
            for i,side in enumerate(SIDES):
                ids=src.HAND_JOINTS[i]
                palm[side]=dict(source=samples[key][side]['status'],
                    orientation_change_deg=prior.angle(w1[20+i]@w0[20+i].T),
                    max_hand_joint_motion_mm=float(1000*np.linalg.norm(joints[ids]-j0[ids],axis=1).max()))
            data[mode]=dict(selected=idx, tried=len(record['trials']), local_pass=sum(t['passes'] for t in record['trials']),
                choice=None if select is None else dict(start=select['start'],twist=select['target_twist']),
                final=select['hand'] if select else record['hand_base'],whole_mesh=expected,palm=palm)
            data['baseline']=dict(final=record['hand_base'],whole_mesh=record['whole_mesh_base'])
            if mode=='hinge':
                label='Early hinge' if select else 'D v3 fallback'
                path=OUT/'export'/(key+'_final.obj')
                cone.KEY=key
                if not path.exists():
                    cone.save_obj(path,vertices,faces)
                final_v,final_f=src.load_obj(path)
                assert np.array_equal(final_f,faces) and np.max(np.abs(final_v-vertices))<1e-8
                meshes[label]=final_v
                data['obj_sha256']=sha(path)
        imgs=[cv2.imread(str(OUT/'images'/f'{key}_{s}.png')) for s in SIDES]
        root=mat(body[21])@mat(pack['global0'])
        data['render']=cone.base.render(key,meshes,faces,root,labels,c['views'],imgs,list(map(read,cameras())),grids)
        data['stereo_planes']=observed[key]['observations']
        records[key]=data
        im=cv2.imread(str(RUN/'assets'/(key+'_obj.jpg')))
        tile=cv2.resize(im,None,fx=.64,fy=.64,interpolation=cv2.INTER_AREA)
        tile=cv2.copyMakeBorder(tile,36,0,0,0,cv2.BORDER_CONSTANT,value=(35,35,35))
        cv2.putText(tile,key,(12,26),cv2.FONT_HERSHEY_SIMPLEX,.75,(245,245,245),1,cv2.LINE_AA)
        tiles.append(tile)
    overview=RUN/'assets/overview.jpg'
    assert cv2.imwrite(str(overview),np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])]))
    totals={}
    for mode in ('baseline','control','hinge'):
        totals[mode]=aggregate([r[mode]['final'] for r in records.values()])
        totals[mode]['full_intersections']=sum(r[mode]['whole_mesh']['total'] for r in records.values())
    write(RUN/'evidence/results.json',dict(cases=records,summary=totals,body_fit=fit_receipt,
          early_fit=read(OUT/'fit.json'),overview_sha256=sha(overview),exit_status=0))


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    job=sys.argv[1]
    if job in ('hinge','control'):
        forearm.main(int(sys.argv[2]),job)
    else:
        {'early':early.main,'measure':measure.main,'render':render}[job]()
