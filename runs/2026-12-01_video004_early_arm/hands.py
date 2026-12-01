"""Check direct attachment of the original WiLoR observations after the body comparison."""
import cv2
import numpy as np
import torch
from early_init import RUN,OUT,body_reference,gate,src,Hinge,sha,read,write
from measure_early_arm import pooled,render
from geometry_terms import cone
from fit_arms import Problem,ArmMesh,ShoulderSurface,proj,full_counts,prior,SIDES,mat


def main():
    torch.set_num_threads(1)
    cases,_ = gate.inputs()
    src.OUT = gate.OUT
    rows,_,cfg,_ = body_reference.load_baseline()
    body_reference.prev.base.fit.camera_files = gate.cameras
    model,Camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face,np.int32)
    parts = proj.groups(layer,faces)
    template = layer.v_template.detach().numpy()
    rest = (layer.J_regressor@layer.v_template).detach().numpy().astype(float)
    cameras = [Camera(p) for p in gate.cameras()]
    means = layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral = np.zeros((53,3),np.float32)
    neutral[23:] = -means
    _,rest_hand = src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    samples = read(gate.RUN/'evidence/hands.json')['samples']
    result = {}
    parents = layer.parents.numpy()
    for row in rows:
        key = row['pair']
        case = cases[key]
        pack = case['pack']
        detections = gate.receipts_for_attachment(key,samples[key])
        reference = src.mesh(layer,case['body'],pack)[0]
        surface = ShoulderSurface(faces,parts,template,rest,reference)
        hinge = Hinge(rest,row['points'],cameras,case['views'])
        stats,states,orient = {},{},{}
        for name,body in [('D v3',case['body']),('Early hinge',np.load(OUT/(key+'_verified.npy')))]:
            _,world = prior.fk(body,pack,rest,parents)
            native,_ = src.attach(body,layer,means,rest_hand,case['views'],detections,key,world)
            _,world = prior.fk(native,pack,rest,parents)
            orient[name]=world
            mesh = ArmMesh(layer,native,pack,{})
            p = Problem(case,pack,model,Camera,cfg,mesh,surface,hinge,True)
            state = mesh.model(torch.zeros((6,3),dtype=torch.float64),torch.zeros(6,dtype=torch.float64))
            d = p.measure(state,surface.hits(state[0]),True)
            stats[name]=pooled(d,hinge.observations)
            v,j=src.mesh(layer,native,pack)
            stats[name]['whole_mesh']=full_counts(v,faces,parts)
            states[name]=v,j
        angles={s:prior.angle(orient['Early hinge'][20+i]@orient['D v3'][20+i].T)
                for i,s in enumerate(SIDES) if samples[key][s]['status']=='WiLoR'}
        result[key]=dict(variants=stats,wilor_palm_change_deg=angles)
        if key=='v004_09':
            (OUT/'assets').mkdir(exist_ok=True)
            proj.RUN = OUT
            photos = [cv2.imread(str(gate.OUT/'images'/f'{key}_{eye}.png')) for eye in src.SIDES]
            labels = np.zeros(len(faces),dtype=np.uint8)
            for index,part in enumerate(('head','L_hand','R_hand'),1):
                labels[parts==part]=index
            result[key]['projection']=cone.base.render(key,{n:v for n,(v,j) in states.items()},faces,
                mat(case['body'][21])@mat(pack['global0']),labels,case['views'],photos,list(map(read,gate.cameras())),{})
            result[key]['image_sha256']=render(key+'_hands',states,faces,mat(case['body'][21])@mat(pack['global0']))
    write(OUT/'hands.json',dict(cases=result,exit_status=0))


if __name__=='__main__':
    main()
