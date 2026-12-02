"""Visualize a rejected trial, selected for inspection by final shoulder intersections."""
import sys
import cv2
import numpy as np
import torch

from paths_local import RUN, OUT, SIDES, read, write, cameras
sys.path.insert(1,str(RUN.parent/'2026-12-02_video004_new_arms'))
from arm_job import early, forearm, prior, proj, cone, inputs, mat, full_counts
from diagnose import flags

def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cases,_=inputs()
    # Largest baseline plane discrepancy among frames that actually tried new poses.
    trials={k:read(OUT/(k+'_forearm.json')) for k in cases}
    key=max((k for k,d in trials.items() if d['selected'] is None and d['trials']),
            key=lambda k:trials[k]['hand_base']['plane'])
    record=trials[key]
    index,trial=min(enumerate(record['trials']),key=lambda it:it[1]['hand']['count'])
    assert not trial['passes']
    c=cases[key]
    orig,pack=c['body'],c['pack']
    src=early.src
    src.OUT=OUT
    model,Camera=src.v3.ref.common.setup_model()
    layer=model.layer['neutral'].eval()
    faces=np.asarray(model.face,np.int32)
    parts=proj.groups(layer,faces)
    labels=np.zeros(len(faces),np.uint8)
    for i,name in enumerate(('head','L_hand','R_hand'),1):
        labels[parts==name]=i
    rest=(layer.J_regressor@layer.v_template).numpy().astype(float)
    means=layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral=np.zeros((53,3),np.float32)
    neutral[23:]=-means
    _,rest_hand=src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    samples=read(RUN/'evidence/hands.json')['samples'][key]
    receipts=early.gate.receipts_for_attachment(key,samples)
    mode,start,step=trial['start'].split('_')
    offset=(early.MODES.index(mode)*len(early.SEEDS)+int(start))*len(cases)
    body=orig.copy()
    with np.load(OUT/'checkpoints.npz') as saved:
        body[:23]=saved[step][offset+list(cases).index(key)]
    for i,side in enumerate(SIDES):
        frame=forearm.elbow_model.Elbow(rest,i)
        angles=frame.decompose(mat(body[17+i]))
        val=trial['target_twist']
        angles[2]=record['base']['elbow'][side]['twist_deg'] if val=='original' else val
        body[17+i]=forearm.rv(frame.compose(angles))
    original_v,_=src.mesh(layer,orig,pack)
    surface=forearm.ShoulderSurface(faces,parts,layer.v_template.detach().numpy(),rest,original_v)
    hinge=forearm.Hinge(rest,c['row']['points'],[Camera(p) for p in cameras()],c['views'])
    problem=forearm.Problem(c,pack,model,Camera,early.load_baseline()[1],None,surface,hinge,True)
    zero=torch.zeros(6,3,dtype=torch.float64)
    feasible={}
    meshes={}
    whole={}
    for name,pose in [('D v3 final',orig),('Rejected trial',body)]:
        world=prior.fk(pose,pack,rest,layer.parents.numpy())[1]
        attached,_=src.attach(pose,layer,means,rest_hand,c['views'],receipts,key,world)
        if name=='Rejected trial':
            for label,params in [('body',pose),('hand',attached)]:
                state=forearm.ArmMesh(layer,params,pack,{}).model(zero,zero[:,0])
                measured=problem.measure(state,surface.hits(state[0]),True)
                assert np.isclose(measured['pixels']['body_px'],trial[label]['pixels']['body_px'])
                feasible[label]=measured['feasible']
        v,_=src.mesh(layer,attached,pack)
        meshes[name]=v
        whole[name]=full_counts(v,faces,parts)
    saved_final,f=src.load_obj(OUT/'export'/(key+'_final.obj'))
    assert np.array_equal(f,faces) and np.max(np.abs(saved_final-meshes['D v3 final']))<1e-8
    assert whole['D v3 final']==record['whole_mesh_base']
    proj.RUN=RUN
    images=[cv2.imread(str(OUT/'images'/f'{key}_{side}.png')) for side in SIDES]
    rendered=cone.base.render(key+'_rejected',meshes,faces,mat(orig[21])@mat(pack['global0']),
                              labels,c['views'],images,list(map(read,cameras())),{})
    write(RUN/'evidence/rejected_example.json',dict(pair=key,trial_index=index,
          inspection_rule='Among fallback frames with trials, largest original weighted elbow-plane discrepancy. Within it, fewest post-attachment shoulder face intersections, then original trial order.',
          start=trial['start'],twist=trial['target_twist'],accepted=trial['passes'],feasible=feasible,
          violating_body_gates=sorted(flags(trial['body'],record['base'])),
          violating_hand_gates=sorted(flags(trial['hand'],record['hand_base'])),
          original=record['hand_base'],candidate=trial['hand'],whole_mesh=whole,render=rendered,exit_status=0))

if __name__=='__main__':
    main()
