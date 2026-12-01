"""Reconstruct the selected wrist-width correction and render the complete body."""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from egosmplx_pipeline.io import read, sha, write

RUN = Path(__file__).resolve().parent
OUT = RUN.parents[1]/'outputs/v004_07_wrist_render'
sys.path.insert(0,str(RUN.parent/'2026-12-01_v004_07_wrist_width'))
from wrist import ArmMesh, ZERO, forearm_check, gate, prior, proj, src, unit
from geometry_terms import cone


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    key='v004_07'
    case=gate.inputs()[0][key]
    body,pack,views=case['body'],case['pack'],case['views']
    model,Camera=src.v3.ref.common.setup_model()
    layer=model.layer['neutral'].eval()
    faces=np.asarray(model.face,np.int32)
    parts=proj.groups(layer,faces)
    rest=(layer.J_regressor@layer.v_template).detach().numpy().astype(float)
    parents=layer.parents.numpy()
    src.OUT=gate.OUT
    means=layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral=np.zeros((53,3),np.float32)
    neutral[23:]=-means
    _,hand_rest=src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    samples=read(gate.RUN/'evidence/hands.json')['samples'][key]
    world=prior.fk(body,pack,rest,parents)[1]
    pose,_=src.attach(body,layer,means,hand_rest,views,gate.receipts_for_attachment(key,samples),key,world)
    baseline=src.mesh(layer,pose,pack)
    receipt=read(RUN.parent/'2026-12-01_v004_07_wrist_width/evidence/results.json')
    original_path=gate.OUT/'export'/read(gate.RUN/'evidence/results.json')['cases'][key]['obj']['name']
    before,topology=src.load_obj(original_path)
    assert sha(original_path)==receipt['mesh_verified_against_archive']
    assert np.array_equal(topology,faces) and np.max(abs(before-baseline[0]))<1e-8
    target=prior.fk(pose,pack,rest,parents)[1][20]
    mesh=ArmMesh(layer,pose,pack,{0:target})
    roll=ZERO[:,0].clone()
    selected=receipt['intervention']['no_added_intersections']
    assert selected['forearm_increment_deg']==-90
    roll[4]=np.deg2rad(selected['forearm_increment_deg'])
    v,j,local,world_final=mesh.model(ZERO,roll)
    changed=mesh.export(local)
    rebuilt=src.mesh(layer,changed,pack)
    assert np.max(abs(rebuilt[0]-v.numpy()))<3e-6
    assert np.max(abs(rebuilt[1][:22]-baseline[1][:22]))<1e-6
    assert np.max(abs(world_final[20].numpy()-target))<1e-6
    from fit_arms import full_counts, mat
    counts=full_counts(v.numpy(),faces,parts)
    assert counts==selected['intersections']
    obj=OUT/'v004_07_corrected.obj'
    cone.KEY=key
    after=cone.save_obj(obj,rebuilt[0],faces)
    proj.RUN=RUN
    labels=np.zeros(len(faces),np.uint8)
    for i,part in enumerate(('head','L_hand','R_hand'),1):
        labels[parts==part]=i
    photos=[]
    image_receipt=read(gate.RUN/'evidence/inputs.json')['cases'][key]['images']
    for side,digest in zip(('left','right'),image_receipt):
        image=gate.OUT/'images'/f'{key}_{side}.png'
        assert sha(image)==digest
        photos.append(cv2.imread(str(image)))
    renders=cone.base.render(key,{'Original D v3 + WiLoR':before,'Corrected wrist':after},faces,
                             mat(body[21])@mat(pack['global0']),labels,views,photos,list(map(read,gate.cameras())),{})
    write(RUN/'evidence/results.json',dict(pair=key,source_sha256=sha(RUN.parent/'2026-12-01_v004_07_wrist_width/evidence/results.json'),
          original_sha256=sha(original_path),corrected_obj_sha256=sha(obj),angle_deg=-90,
          maximum_joint_delta_mm=float(1000*np.linalg.norm(rebuilt[1][:22]-baseline[1][:22],axis=1).max()),
          left_palm_matrix_max_difference=float(np.max(abs(world_final[20].numpy()-target))),intersections=counts,
          selected_wrist_deg=selected['wrist_deg'],renders=renders,exit_status=0))
    print('Rendered original and corrected wrist',flush=True)


if __name__=='__main__':
    main()
