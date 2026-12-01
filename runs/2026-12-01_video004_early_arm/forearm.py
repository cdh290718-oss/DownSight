"""Pair 09 follow-up. Redistribute distal twist, with native WiLoR verified after attachment."""
import sys
import numpy as np
import cv2
import torch
from early_init import OUT,gate,body_reference,src,Hinge,read,write,sha
from measure_early_arm import pooled,render,panel
from fit_arms import (Problem,ArmMesh,ShoulderSurface,proj,prior,mat,rv,elbow_model,SLACK,SHAPE_SLACK,
                      full_counts,as_t,SIDES)
from geometry_terms import cone


def main(index,mode='hinge'):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    assert mode in ('hinge','control')
    cases,_=gate.inputs()
    key=f'v004_{index+1:02d}'
    stem=key if mode=='hinge' else key+'_control'
    case=cases[key]
    orig,pack=case['body'],case['pack']
    rows,_,cfg,_=body_reference.load_baseline()
    body_reference.prev.base.fit.camera_files=gate.cameras
    model,Camera=src.v3.ref.common.setup_model()
    layer=model.layer['neutral'].eval()
    faces=np.asarray(model.face,np.int32)
    parts=proj.groups(layer,faces)
    template=layer.v_template.detach().numpy()
    rest=(layer.J_regressor@layer.v_template).detach().numpy().astype(float)
    root=mat(orig[21])@mat(pack['global0'])
    original_v,original_j=src.mesh(layer,orig,pack)
    surf=ShoulderSurface(faces,parts,template,rest,original_v)
    hinge=Hinge(rest,case['row']['points'],[Camera(p) for p in gate.cameras()],case['views'])
    arms=[elbow_model.Elbow(rest,i) for i in range(2)]
    problem=Problem(case,pack,model,Camera,cfg,None,surf,hinge,True)
    zero=torch.zeros(6,3,dtype=torch.float64)
    def measure(pose):
        mesh=ArmMesh(layer,pose,pack,{})
        state=mesh.model(zero,zero[:,0])
        data=problem.measure(state,surf.hits(state[0]),True)
        report=pooled(data,hinge.observations)
        _,fold=surf.edge_values(state[0])
        for i,s in enumerate(SIDES):
            f=fold[surf.edge_sides==i]
            report['sides'][s]['absolute_over45']=int((f>45).sum())
            report['sides'][s]['absolute_over60']=int((f>60).sum())
            report['sides'][s]['wrist_local_deg']=float(np.rad2deg(np.linalg.norm(pose[19+i])))
        return report,data['feasible']
    def guard(v,reference):
        if any(v['pixels'][k]>reference['pixels'][k]+slack for k,slack in SLACK.items()):
            return False
        for s in SIDES:
            a,b=v['sides'][s],reference['sides'][s]
            e=v['elbow'][s]
            previous=reference['elbow'][s]['hinge_to_stereo_plane_deg']
            if previous is not None and e['hinge_to_stereo_plane_deg']>previous+3:
                return False
            if not elbow_model.legal(np.array([e[n] for n in ('flexion_deg','side_bend_deg','twist_deg')])):
                return False
            if any(a[k]>b[k] for k in ('count','deep_count','depth_above_mm','deep_contact_area_mm2','absolute_over45','absolute_over60')):
                return False
            if any(a[k]>b[k]+v for k,v in SHAPE_SLACK.items() if k!='new_sharp_edges'):
                return False
            if a['wrist_local_deg']>max(100.,b['wrist_local_deg']+.01):
                return False
        return True
    base,_=measure(orig)
    controls=read(OUT/'evaluation.json')['cases'][key]['metrics']
    saved=dict(np.load(OUT/'checkpoints.npz'))
    src.OUT=gate.OUT
    samples=read(gate.RUN/'evidence/hands.json')['samples'][key]
    detections=gate.receipts_for_attachment(key,samples)
    means=layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral=np.zeros((53,3),np.float32)
    neutral[23:]=-means
    _,rh=src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    def attach(pose):
        world=prior.fk(pose,pack,rest,layer.parents.numpy())[1]
        return src.attach(pose,layer,means,rh,case['views'],detections,key,world)[0]
    original_hand=attach(orig)
    hand_base,_=measure(original_hand)
    trials=[]
    options=[]
    for name,source in controls.items():
        if not name.startswith(mode+'_') or any(source['pixels'][k]>base['pixels'][k]+v for k,v in SLACK.items()):
            continue
        _,j,step=name.split('_')
        body=orig.copy()
        body[:23]=saved[step][index+10*((3 if mode=='hinge' else 0)+int(j))]
        original_chain=src.mesh(layer,body,pack)[1][:22]
        for value in ('original',-85.,-45.,0.,45.,85.):
            trial=body.copy()
            for i,(s,frame) in enumerate(zip(SIDES,arms)):
                angles=frame.decompose(mat(body[17+i]))
                angles[2]=base['elbow'][s]['twist_deg'] if value=='original' else value
                trial[17+i]=rv(frame.compose(angles))
            mesh,joints=src.mesh(layer,trial,pack)
            chain_error=float(abs(original_chain-joints[:22]).max()*1000)
            assert chain_error<.002
            v,ok=measure(trial)
            hand=attach(trial)
            w,wok=measure(hand)
            passing=bool(ok and wok and guard(v,base) and guard(w,hand_base))
            trials.append(dict(start=name,target_twist=value,center_delta_mm=chain_error,
                               body=v,hand=w,passes=passing))
            if passing:
                options.append((v['sharp']+w['sharp']+.3*((v['plane'] or 0)+(w['plane'] or 0)),len(trials)-1,trial,hand))
    chosen=None
    base_full=full_counts(src.mesh(layer,original_hand,pack)[0],faces,parts)
    for _,idx,trial,hand in sorted(options,key=lambda x:x[0]):
        full=full_counts(src.mesh(layer,hand,pack)[0],faces,parts)
        trials[idx]['whole_mesh']=full
        if any(full[k]>base_full[k] for k in ('total','hand_internal','hand_external')):
            continue
        chosen=idx
        break
    report=dict(trials=trials,selected=chosen,base=base,hand_base=hand_base,whole_mesh_base=base_full,exit_status=0)
    if chosen is not None:
        v,j=src.mesh(layer,hand,pack)
        cone.KEY=key
        path=OUT/(stem+'_twist_wilor.obj')
        if path.exists():
            loaded,topology=src.load_obj(path)
            assert np.array_equal(topology,faces) and np.max(np.abs(v-loaded))<1e-8
            v=loaded
        else:
            v=cone.save_obj(path,v,faces)
        states={'D v3 + WiLoR':src.mesh(layer,original_hand,pack),'Early hinge + WiLoR':(v,j)}
        report['obj_sha256']=sha(path)
        report['picture_sha256']=render(stem+'_twist_wilor',states,faces,root)
        cropped=[]
        for angle in (20,-40):
            view=root@mat([0,np.deg2rad(angle),0])
            center=original_j[[16,17]].mean(0)@view
            cropped.append(np.hstack([panel(st,faces,view,center,950,label,False) for label,st in states.items()]))
        dest=OUT/(stem+'_twist_zoom.jpg')
        assert cv2.imwrite(str(dest),np.vstack(cropped))
        report['zoom_sha256']=sha(dest)
        proj.RUN=OUT
        (OUT/'assets').mkdir(exist_ok=True)
        photos=[cv2.imread(str(gate.OUT/'images'/f'{key}_{s}.png')) for s in SIDES]
        labels=np.zeros(len(faces),dtype=np.uint8)
        for i,part in enumerate(('head','L_hand','R_hand'),1):
            labels[parts==part]=i
        report['projection']=cone.base.render(stem+'_twist',{n:st[0] for n,st in states.items()},faces,
                root,labels,case['views'],photos,list(map(read,gate.cameras())),{})
        w0=prior.fk(original_hand,pack,rest,layer.parents.numpy())[1]
        w1=prior.fk(hand,pack,rest,layer.parents.numpy())[1]
        report['palm_change_deg']={s:prior.angle(w1[20+i]@w0[20+i].T) for i,s in enumerate(SIDES) if samples[s]['status']=='WiLoR'}
    write(OUT/(stem+'_forearm.json'),report)
    print('Feasible',len(options),'final',chosen,flush=True)


if __name__=='__main__':
    mode='control' if '--control' in sys.argv else 'hinge'
    for index in map(int,[x for x in sys.argv[1:] if x!='--control'] or [8]):
        main(index,mode)
