"""Revisit the three flagged poses with the original world wrist orientations."""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from egosmplx_pipeline.io import read, sha, write

RUN = Path(__file__).resolve().parent
OUT = RUN.parents[1]/'outputs/video34_arm_review'
GALLERY = RUN.parent/'2026-12-01_video34_early_arm_gallery'
sys.path.insert(0,str(RUN.parent/'2026-12-01_video004_shoulder_hinge'))
from fit_arms import (ArmMesh,Hinge,Problem,ShoulderSurface,ARMS,SIDES,SLACK,SHAPE_SLACK,
                      full_counts,gate,mat,matrix_angle,prior,proj,src)
from geometry_terms import cone

KEYS = ('v004_07','v003_04','v003_07')
ZERO = torch.zeros((6,3),dtype=torch.float64)


def hands_delta(a,b):
    return {s:float(np.max(np.linalg.norm((a-b)[indices],axis=1))*1000)
            for s,indices in zip(SIDES,src.HAND_JOINTS)}


def select(key,case,model,camera,layer,faces,parts,reference,baseline,previous,only_previous):
    c = case['pack']
    v0,j0 = baseline
    rest = (layer.J_regressor@layer.v_template).detach().numpy().astype(float)
    parents = layer.parents.numpy()
    world0 = prior.fk(reference,c,rest,parents)[1]
    targets = {i:world0[20+i] for i in range(2)}
    mesh = ArmMesh(layer,reference,c,targets)
    cfg = read(gate.OUT/'fit'/str(int(key[1:4]) - 3)/'protocol.json')
    stereo = Hinge(rest,case['row']['points'],[camera(p) for p in gate.cameras()],case['views'])
    surface = ShoulderSurface(faces,parts,layer.v_template.detach().numpy(),rest,v0)
    problem = Problem(case,c,model,camera,cfg,mesh,surface,stereo,True)
    state0 = mesh.model(ZERO,ZERO[:,0])
    wrist0 = state0[1][20:22].detach()
    inverse_palms = torch.as_tensor(world0[20:22].transpose(0,2,1))
    rest_axes = stereo.basis[:,:,2]*stereo.sign[:,:1]

    @torch.no_grad()
    def measure(state):
        vertices,joints,local,world = state
        hits = surface.hits(vertices)
        stats = problem.measure(state,hits,True)
        _,fold = surface.edge_values(vertices)
        for i,s in enumerate(SIDES):
            stats['shoulder'][s]['over60'] = int((fold[surface.edge_sides==i]>60).sum())
            stats['shoulder'][s]['wrist_deg'] = float(torch.rad2deg(matrix_angle(local[20+i])))
        palm_delta = torch.rad2deg(matrix_angle(world[20:22]@inverse_palms))
        stats['palms_deg'] = dict(zip(SIDES,palm_delta.tolist()))
        stats['wrist_center_mm'] = (1000*(joints[20:22]-wrist0).norm(dim=-1)).tolist()
        return stats

    ref = measure(state0)
    base_full = full_counts(v0,faces,parts)
    options = []
    search = []

    def value(d):
        shoulder = sum(s['deep_count']+s['depth_above_mm']*.6+1.4*s['over60']+.5*s['new_sharp_edges']
                       for s in d['shoulder'].values())
        hinge = sum(abs(e['side_bend_deg'])*.35+max(0,-15-e['flexion_deg'])+
                    (e['hinge_to_stereo_plane_deg'] or 0)*1.1 for e in d['elbow'].values())
        return shoulder+hinge+2*d['pixels']['body_px']

    def rejects(d):
        failure = []
        if not d['feasible']:
            failure.append('original_caps_or_depth')
        if any(d['pixels'][k]>ref['pixels'][k]+limit for k,limit in SLACK.items()):
            failure.append('stereo')
        if max(d['wrist_center_mm'])>(.30 if key=='v003_07' else 12):
            failure.append('wrist_center')
        if max(d['palms_deg'].values())>.001:
            failure.append('original_palms')
        for side in SIDES:
            a,b=d['shoulder'][side],ref['shoulder'][side]
            e=d['elbow'][side]
            if any(a[k]>b[k]+.001 for k in ('count','deep_count','depth_above_mm','over60')):
                failure.append(side+'_collision_or_fold')
            if any(a[k]>b[k]+slack for k,slack in SHAPE_SLACK.items() if k!='new_sharp_edges'):
                failure.append(side+'_shape')
            if a['wrist_deg']>max(100,b['wrist_deg']+.02):
                failure.append(side+'_wrist_range')
            if abs(e['twist_deg'])>max(105,abs(ref['elbow'][side]['twist_deg'])+.02):
                failure.append(side+'_forearm_twist')
            if e['hinge_to_stereo_plane_deg'] is not None and e['hinge_to_stereo_plane_deg']>ref['elbow'][side]['hinge_to_stereo_plane_deg']+3:
                failure.append(side+'_hinge_axis')
        return failure

    def record(state,label):
        d=measure(state)
        result=dict(label=label,score=value(d),rejected=rejects(d),metrics=d)
        search.append(result)
        if not result['rejected'] and result['score']<value(ref)-1e-5:
            options.append((result['score'],len(search)-1,mesh.export(state[2])))
        return result

    def build(roll):
        return mesh.model(ZERO,torch.as_tensor(np.deg2rad(roll),dtype=torch.float64))

    def finish():
        selection=None
        for _,index,pose in sorted(options,key=lambda x:x[0]):
            v,j=src.mesh(layer,pose,c)
            counts=full_counts(v,faces,parts)
            search[index]['whole_mesh']=counts
            if any(counts[k]>limit for k,limit in base_full.items()):
                search[index]['rejected'].append('whole_mesh')
                continue
            joint_drift = hands_delta(j,j0)
            search[index]['hand_joint_max_delta_mm'] = joint_drift
            if key=='v003_07' and max(joint_drift.values())>1.0:
                search[index]['rejected'].append('original_hands')
                continue
            selection=index
            break
        final=reference if selection is None else pose
        result=dict(fallback=selection is None,chosen=selection,original=ref,whole_mesh_original=base_full,
                    observations=stereo.observations,trials=search)
        if selection is not None:
            result['final']=search[selection]['metrics']
            result['whole_mesh_final']=search[selection]['whole_mesh']
        else:
            result['final']=ref
            result['whole_mesh_final']=base_full
        return final,result

    if only_previous:
        previous_mesh=ArmMesh(layer,previous,c,targets)
        for left in (-60,-45,-30,0):
            for right in (15,30,45,60):
                roll=np.deg2rad([0,0,0,0,left,right])
                anchored=previous_mesh.model(ZERO,torch.as_tensor(roll))
                d=measure(anchored)
                search.append(dict(label=dict(kind='previous_with_original_palms',forearm_roll_deg=[left,right]),
                                   score=value(d),rejected=rejects(d),metrics=d))
                if not search[-1]['rejected'] and value(d)<value(ref)-1e-5:
                    options.append((value(d),len(search)-1,previous_mesh.export(anchored[2])))
        return finish()

    observed = []
    for i,(s,e) in enumerate(((16,18),(17,19))):
        axis = state0[1][e]-state0[1][s]
        axis = axis/axis.norm()
        h = state0[3][s]@rest_axes[i]
        a,b = [u-axis*(axis@u) for u in (h,stereo.normal[i])]
        goal=float(torch.rad2deg(torch.atan2(axis@torch.cross(a,b,dim=0),a@b)))
        observed.append(goal if stereo.observations[i]['weight'] else 0.)
    current = np.zeros(6)
    starts = []
    for side in [0,1,0,1]:
        best = value(measure(build(current)))
        for angle in sorted(set([-145.,-120.,-90.,-65.,-35.,-15.,0.,15.,35.,65.,90.,120.,145.,
                                 observed[side],observed[side]*.55])):
            for collar,forearm in [(0.,0.),(-25.,0.),(25.,0.),(0.,-35.),(0.,35.),
                                   (0.,-85.),(0.,85.),(0.,-130.),(0.,130.)]:
                roll = current.copy()
                roll[[side,side+2,side+4]] = [collar,angle,forearm]
                result = record(build(roll),dict(kind='axial_grid',roll_deg=roll.tolist()))
                relaxed = result['score'] + 65*len(result['rejected'])
                if relaxed<best:
                    current,best=roll,relaxed
        starts.append(current.copy())

    if key=='v004_07':
        rng = np.random.default_rng(407)
        for width in (12.,26.):
            for _ in range(110):
                roll = rng.uniform(-width,width,6)
                record(build(roll),dict(kind='small_rolls',roll_deg=roll.tolist()))

    goal = np.zeros(6)
    goal[2:4]=observed
    wrist_search = np.zeros(6)
    wrist_search[2:4] = [-20,20]
    unique_starts = dict.fromkeys(tuple(r) for r in [np.zeros(6),starts[-1],goal,.55*goal,wrist_search])
    for roll in unique_starts:
        roll = np.asarray(roll)
        angular = ZERO.clone().requires_grad_()
        twist = torch.as_tensor(np.deg2rad(roll),dtype=torch.float64).requires_grad_()
        parameters = [twist] if key=='v003_07' else [twist,angular]
        opt = torch.optim.Adam(parameters,lr=.008)
        for step in range(111):
            opt.zero_grad(set_to_none=True)
            state = mesh.model(angular if key!='v003_07' else ZERO,twist)
            v,j,local,world=state
            if step%5==0:
                hits=surface.hits(v)
                record(state,dict(kind='refine',seed=roll.tolist(),step=step))
            loss,_,_=problem.objective(*state,hits,True)
            _,fold=surface.edge_values(v)
            loss=loss+.008*((fold-55).relu()/20).square().mean()
            rms = [((j[20:22]-wrist0)/.008).square().mean(),
                   ((torch.rad2deg(matrix_angle(local[20:22]))-100).relu()/30).square().mean()]
            caps=(torch.rad2deg(matrix_angle(local[list(ARMS)]))-problem.arm_caps).relu()
            loss=loss+.018*rms[0]+.008*rms[1]+.003*(caps/10).square().mean()
            angles,_ = stereo.values(local,world)
            loss=loss+.012*((angles[:,2].abs()-105).relu()/45).square().mean()
            if key=='v004_07':
                selected = j[problem.indices]
                pixels = torch.stack([cam.world2camera_pytorch(selected@t[:3,:3].T+t[:3,3])
                                      for cam,t in zip(problem.body.cameras,problem.transforms)])
                for name in ('shoulder','elbow','wrist'):
                    mask = problem.masks[name]
                    penalty = ((pixels-problem.xy)[mask]/15).square().sum(dim=-1).mean()
                    loss = loss+.008*penalty
            if step==110:
                break
            loss.backward()
            assert all(torch.isfinite(p.grad).all() for p in parameters)
            opt.step()
            with torch.no_grad():
                angular.clamp_(-.28,.28)
                twist.clamp_(-np.pi,np.pi)

    if key=='v003_07':
        previous_mesh=ArmMesh(layer,previous,c,targets)
        anchored=previous_mesh.model(ZERO,ZERO[:,0])
        d=measure(anchored)
        search.append(dict(label=dict(kind='previous_with_original_palms'),score=value(d),rejected=rejects(d),metrics=d))
        if not search[-1]['rejected'] and value(d)<value(ref)-1e-5:
            options.append((value(d),len(search)-1,previous_mesh.export(anchored[2])))
    return finish()


def main(key,only_previous=False):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cases,_ = gate.inputs()
    case = cases[key]
    c,body = case['pack'],case['body']
    evidence=read(GALLERY/'evidence'/f'video{key[1:4]}.json')['cases'][key]
    model,camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    rest = (layer.J_regressor@layer.v_template).detach().numpy().astype(float)
    parents = layer.parents.numpy()
    faces = np.asarray(model.face,np.int32)
    parts = proj.groups(layer,faces)
    src.OUT = gate.OUT
    samples=read(gate.RUN/'evidence/hands.json')['samples'][key]
    means = layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral = np.zeros((53,3),np.float32)
    neutral[23:] = -means
    _,rh = src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    world = prior.fk(body,c,rest,parents)[1]
    baseline_pose,_ = src.attach(body,layer,means,rh,case['views'],gate.receipts_for_attachment(key,samples),key,world)
    baseline = src.mesh(layer,baseline_pose,c)
    archive = read(gate.RUN/'evidence/results.json')['cases'][key]['obj']
    old_obj = gate.OUT/'export'/archive['name']
    assert sha(old_obj)==archive['sha256']
    old,top = src.load_obj(old_obj)
    assert np.array_equal(top,faces) and np.max(abs(old-baseline[0]))<1e-8
    gallery_out = RUN.parents[1]/'outputs/video34_early_arm_gallery'/key[1:4]
    previous_obj = gallery_out/(key+'_final.obj')
    assert sha(previous_obj)==evidence['obj_sha256']
    previous_v,top = src.load_obj(previous_obj)
    assert np.array_equal(top,faces)
    previous_pose = np.load(gallery_out/(key+'_selected_hand.npy')) if evidence['adopted'] else baseline_pose
    vprev,jprev = src.mesh(layer,previous_pose,c)
    assert np.max(abs(previous_v-vprev))<1e-8
    pose,report = select(key,case,model,camera,layer,faces,parts,baseline_pose,baseline,previous_pose,only_previous)
    v,j = src.mesh(layer,pose,c)
    prev_world = prior.fk(previous_pose,c,rest,parents)[1]
    final_world = prior.fk(pose,c,rest,parents)[1]
    world_ref = prior.fk(baseline_pose,c,rest,parents)[1]
    report['hand_cues'] = {s:samples[s]['status'] for s in SIDES}
    report['hand_joint_max_displacement_from_original_mm'] = dict(previous=hands_delta(jprev,baseline[1]),final=hands_delta(j,baseline[1]))
    report['palm_from_original_deg'] = {tag:{s:float(prior.angle(w[20+i]@world_ref[20+i].T))
                                          for i,s in enumerate(SIDES)}
                                        for tag,w in [('previous',prev_world),('final',final_world)]}
    report['mesh_inputs'] = dict(original_sha256=archive['sha256'],previous_sha256=evidence['obj_sha256'])
    report['previous_report_metrics']=evidence['final']
    cone.KEY=key
    stem=key+'_anchor' if only_previous else key
    obj=OUT/(stem+'_reviewed_mesh.obj')
    if not obj.exists():
        cone.save_obj(obj,v,faces)
    reloaded,top=src.load_obj(obj)
    assert np.array_equal(top,faces) and np.max(abs(v-reloaded))<1e-8
    report['obj_sha256']=sha(obj)
    scenes={'Original D v3':old}
    if evidence['adopted']:
        scenes['Previous result']=previous_v
    scenes['Revised' if not report['fallback'] else 'Original retained']=reloaded
    proj.RUN=RUN
    cameras=list(map(read,gate.cameras()))
    photos=[]
    digests=read(gate.RUN/'evidence/inputs.json')['cases'][key]['images']
    for eye,digest in zip(SIDES,digests):
        path=gate.OUT/'images'/f'{key}_{eye}.png'
        assert sha(path)==digest
        photos.append(cv2.imread(str(path)))
    labels=np.zeros(len(faces),dtype=np.uint8)
    for i,part in enumerate(('head','L_hand','R_hand'),1):
        labels[parts==part]=i
    report['renders']=cone.base.render(stem,scenes,faces,mat(body[21])@mat(c['global0']),labels,case['views'],photos,cameras,{})
    report['exit_status']=0
    write(RUN/'evidence'/(stem+'.json'),report)
    print(key,'selected',report['chosen'],flush=True)


if __name__=='__main__':
    assert sys.argv[1] in KEYS
    only_previous = sys.argv[2:]==['--anchor']
    assert not sys.argv[2:] or (sys.argv[1]=='v003_07' and only_previous)
    main(sys.argv[1],only_previous)
