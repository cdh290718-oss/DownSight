"""Optimize conical mesh collision terms starting at the archived original D v3 pose."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT/'outputs/video004_conical_from_dv3_20261130'
spec = spec_from_file_location('conical_losses', RUN.parent/'2026-11-30_video004_conical_collision/conical_fit.py')
cone = module_from_spec(spec)
spec.loader.exec_module(cone)
old,base,prior,proj,gate,src = cone.old,cone.base,cone.prior,cone.proj,cone.gate,cone.src
read,write,sha,mat,rv = cone.read,cone.write,cone.sha,cone.mat,cone.rv
as_t,sqnorm,rotation = cone.as_t,cone.sqnorm,cone.exp_rotation
KEY = 'v004_09'
ARMS = (13,14,16,17,18,19)
NEXT = (16,17,18,19,20,21)
TORSO_ELBOW_ARM_CAP = (22.,22.,30.,30.,34.,34.)
AXIAL_CAPS = (65.,65.,177.,177.,177.,177.)
SHIFT_SLACK = 2.
STEPS = 170


class Mesh(cone.Mesh):
    def __init__(self, layer, pose, pack):
        super().__init__(layer,pose,pack)
        axes = self.rest[list(NEXT)]-self.rest[list(ARMS)]
        self.axes = axes/torch.linalg.vector_norm(axes,dim=1,keepdim=True)

    def model(self, fingers, joints_delta, roll):
        local = list(self.local.unbind())
        for index,change in zip(ARMS,rotation(joints_delta)):
            local[index] = local[index]@change
        # These coordinate directions permit large rotations without moving a child center.
        for a,b,change in zip(ARMS,NEXT,rotation(roll[:,None]*self.axes)):
            if b<20:
                local[b] = change.T@local[b]
            local[a] = local[a]@change
        local[25:] = (self.local[25:]@rotation(fingers)).unbind()
        world,joints = [local[0]],[self.root]
        for i,p in enumerate(self.parents[1:],1):
            joints.append(joints[p]+world[p]@self.pairwise_offsets[i-1])
            if i in (20,21):
                target = self.left_target if i==20 else self.right_target
                local[i] = world[p].T@target
            world.append(world[p]@local[i])
        world,joints,local = torch.stack(world),torch.stack(joints),torch.stack(local)
        posed = self.template + (((local[1:]-self.eye).reshape(-1)@self.correctives).reshape(-1,3))
        translation = joints-(world@self.rest[:,:,None]).squeeze(-1)
        weighted = (self.weights@world.reshape(-1,9)).reshape(-1,3,3)
        vertices = (weighted@posed[:,:,None]).squeeze(-1)+self.weights@translation
        return vertices,joints,local

    def to_pose(self, local):
        pose = self.pose.copy()
        rot = local.detach().numpy()
        ids = np.array((*ARMS,20,21))
        pose[ids-1] = rv(rot[ids])
        pose[23:] = rv(rot[25:])-self.mean
        return pose


class Sections:
    def __init__(self, template, rest, faces, reference):
        self.cuts = []
        for i in range(2):
            e,w = rest[[18+i,20+i]]
            length = np.linalg.norm(w-e)
            for offset in (-length*1000, -length*1000+27., -22., 0.):
                cut = old.audit.section(template,faces,w,(w-e)/length,offset)
                self.cuts.append(tuple(as_t(x) if j==2 else torch.as_tensor(x,dtype=torch.long)
                                       for j,x in enumerate(cut)))
        self.reference = self.diam(as_t(reference))
    def diam(self, vertices):
        sizes = []
        for left,right,t in self.cuts:
            points = vertices[left]*(1-t)+vertices[right]*t
            q = points-points.mean(0)
            area = torch.linalg.vector_norm(torch.cross(q,torch.roll(q,-1,0),dim=-1).sum(0))*.5
            sizes.append(2000*torch.sqrt(area.clamp_min(1e-14)/torch.pi))
        return torch.stack(sizes)


def fit_arm_groups(detector,pairs):
    labels = detector.parts[pairs]
    left,right = labels.T
    arm = np.isin(labels,('L_upperarm','R_upperarm','L_forearm','R_forearm')).all(1)
    mask = arm & ~detector.shoulder[pairs].all(1)
    return pairs[mask]


def trace_metrics(stats, radius_detector, positions, vertices):
    pairs = radius_detector.find(vertices,full=True)
    c = radius_detector.counts(pairs)
    c['arm_excluding_shoulder'] = len(fit_arm_groups(radius_detector,pairs))
    return {**c,**stats.projection_stats(positions)}


def optimize(stats,mesh,detector,sections,initial,base_px,search_weight):
    fingers = torch.zeros((30,3),dtype=torch.float64,requires_grad=True)
    arm = torch.zeros((6,3),dtype=torch.float64,requires_grad=True)
    twist = as_t(initial).clone().requires_grad_()
    params = (fingers,arm,twist)
    opt = torch.optim.Adam([{'params':fingers,'lr':.013},{'params':arm,'lr':.006},
                            {'params':twist,'lr':.026}])
    caps = as_t(np.deg2rad(TORSO_ELBOW_ARM_CAP))[:,None]
    roll_cap = as_t(np.deg2rad(AXIAL_CAPS))
    history, best = [],None
    joint_mask = np.array([p['native_index'] in (16,17,18,19,20,21) for p in stats.fit.points])
    canonical, _ = prior.fk(mesh.pose,mesh.pack,mesh.rest.numpy(),mesh.parents)
    canonical = as_t(canonical)
    for step in range(STEPS+1):
        v,j,local = mesh.model(fingers,arm,twist)
        pairs = detector.find(v.detach().numpy())
        groups = detector.groups(pairs)
        terms = {name:cone.penalty(v,detector.tfaces,group)/stats.scales[name] for name,group in groups.items()}
        reproj = stats.project(j)
        err = sqnorm((reproj-stats.observe)[:,joint_mask]/10.)[stats.valid[:,joint_mask]]
        diam = sections.diam(v)
        deficit = torch.relu(.90*sections.reference-diam)/7.
        excessive = torch.relu(diam-1.15*sections.reference)/10.
        prior_term = .25*sqnorm(fingers).mean()+.4*sqnorm(arm).mean()+.02*twist.square().mean()
        position_term = .65*err.mean()+.45*sqnorm((j[[18,19,20,21]]-canonical[[18,19,20,21]])/.045).mean()
        loss = search_weight*(1.7*terms['shoulder']+.55*terms['hand_internal']+.75*terms['hand_other'])
        loss = loss+prior_term+position_term+.75*deficit.square().mean()+.25*excessive.square().mean()
        with torch.no_grad():
            c = detector.counts(pairs)
            px = stats.projection_stats(j)
            acceptable = px['rmse_px']<=base_px+SHIFT_SLACK
            rank = (float(loss) + .014*c['shoulder']+.004*(c['left_hand_internal']+c['right_hand_internal'])+
                    .02*c['left_hand_left_thigh'])
            if acceptable and (best is None or rank<best[0]):
                best = (rank,mesh.to_pose(local),{**c,**px,'step':step,'loss':float(loss),
                    'diameters_mm':diam.tolist(),'loss_terms':{k:float(val) for k,val in terms.items()}})
            if step%25==0 or step==STEPS:
                history.append(dict(step=step,**c,**px,total_loss=float(loss)))
                print('run',search_weight,'step',step,'shoulder',c['shoulder'],'hands',
                      c['left_hand_internal']+c['right_hand_internal'],'wrist/leg',c['left_hand_left_thigh'],
                      'RMSE',round(px['rmse_px'],2),flush=True)
        if step==STEPS:
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        assert all(x.grad.isfinite().all() for x in params)
        if step==0:
            history[-1]['gradient_norms'] = [float(torch.linalg.vector_norm(p.grad)) for p in params]
        torch.nn.utils.clip_grad_norm_(params,8.)
        opt.step()
        with torch.no_grad():
            for p,cap in ((fingers,np.deg2rad(28.)),(arm,caps)):
                norm = torch.linalg.vector_norm(p,dim=1,keepdim=True)
                p.mul_(cap/torch.maximum(norm,as_t(cap)))
            twist.clamp_(-roll_cap,roll_cap)
    assert best is not None
    return best,history


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cases,fits = gate.inputs()
    case = cases[KEY]
    body,pack,views = case['body'],case['pack'],case['views']
    assert not pack['betas'].any()
    body_audit = read(RUN.parent/'2026-11-30_video004_dv3_shoulder_audit/evidence/results.json')
    assert body_audit['body_fits']==fits
    inputs = read(gate.RUN/'evidence/inputs.json')
    samples = read(gate.RUN/'evidence/hands.json')['samples'][KEY]
    hand_receipts = read(gate.RUN/'evidence/results.json')['cases'][KEY]
    model,Camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    src.OUT,proj.RUN = gate.OUT,RUN
    template = layer.v_template.numpy().astype(float)
    rest = (layer.J_regressor@layer.v_template).numpy().astype(float)
    parents = layer.parents.numpy()
    faces = np.asarray(model.face,np.int32)
    parts = proj.groups(layer,faces)
    means = layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral = np.zeros((53,3),np.float32)
    neutral[23:] = -means
    _,rest_hand = src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    _,world = prior.fk(body,pack,rest,parents)
    native,receipts = src.attach(body,layer,means,rest_hand,views,
                                  gate.receipts_for_attachment(KEY,samples),KEY,world)
    # Only append native WiLoR rotations to the original body; no corrected shoulder is read.
    assert np.array_equal(native[:19],body[:19])
    _,native_world = prior.fk(native,pack,rest,parents)
    targets = {i:native_world[20+i] for i in (0,1)}
    cameras = gate.cameras()
    assert [sha(p) for p in cameras]==inputs['cameras']
    pose_mesh = Mesh(layer,native,pack)
    fit = old.balance.Balance(case,rest,parents,[Camera(p) for p in cameras],native,targets,(0,1))
    monitor = old.Search(fit,body,native,template,rest,faces,parts,layer)
    detector = cone.Detector(faces,parts,monitor.shoulder_union)
    zero_f,zero_a,zero_t = as_t(np.zeros((30,3))),as_t(np.zeros((6,3))),np.zeros(6)
    raw,raw_j = src.mesh(layer,body,pack)
    initial,initial_j = src.mesh(layer,native,pack)
    archived = gate.OUT/'export'/hand_receipts['obj']['name']
    assert sha(archived)==hand_receipts['obj']['sha256']
    old_vertices,old_faces = src.load_obj(archived)
    assert np.array_equal(old_faces,faces) and np.max(np.abs(initial-old_vertices))<1e-8
    v,j,_ = pose_mesh.model(zero_f,zero_a,as_t(zero_t))
    assert np.max(np.abs(v.numpy()-initial))<2e-6
    assert np.max(np.abs(raw_j[:22]-initial_j[:22]))<1e-6
    assert np.max(np.abs(j[:22].numpy()-initial_j[:22]))<2e-6
    stats = cone.Refine(pose_mesh,detector,fit,v,j)
    sections = Sections(template,rest,faces,raw)

    def measurements(pose):
        v,j = src.mesh(layer,pose,pack)
        pair = detector.find(v,full=True)
        _,orient = prior.fk(pose,pack,rest,parents)
        c = detector.counts(pair)
        c['arm_excluding_shoulder'] = len(fit_arm_groups(detector,pair))
        target_pairs = detector.groups(pair)
        result = dict(**c,**stats.projection_stats(as_t(j)),
            wrist_to_wilor_deg={s:prior.angle(orient[20+i]@targets[i].T) for i,s in enumerate(src.SIDES)},
            conical_raw={name:float(cone.penalty(as_t(v),detector.tfaces,p)) for name,p in target_pairs.items()},
            elbow_and_wrist_diameters_mm=sections.diam(as_t(v)).tolist(),
            full_pairs=old.crossing_stats(v,faces,parts)['pairs'])
        return result,v

    rows = {}
    rows['original_dv3'],_ = measurements(body)
    rows['direct_wilor'],_ = measurements(native)
    print('initial',rows['original_dv3']['shoulder'],rows['direct_wilor']['shoulder'],flush=True)
    assert rows['original_dv3']['shoulder']==body_audit['shoulder_intersections']['dv3']['total']==169
    best,trace = optimize(stats,pose_mesh,detector,sections,zero_t,rows['direct_wilor']['rmse_px'],1.)
    runs = [dict(start='original Dv3 and native WiLoR',initial_axial_deg=zero_t.tolist(),
                 best=best[2],history=trace)]
    selected = best[1]
    if best[2]['shoulder'] > 18:
        # Derive roll candidates from the original D v3 chain. Pick the axial initialization
        # by this run's cone loss and native elbow/wrist sections before repeating refinement.
        axes = np.zeros(6)
        for group in range(3):
            for side in range(2):
                neighbors = []
                index = side+2*group
                for degrees in (0.,-145.,-115.,-85.,-55.,-25.,25.,55.,85.,115.,145.):
                    x = axes.copy()
                    x[index] = np.deg2rad(np.clip(degrees,-AXIAL_CAPS[index],AXIAL_CAPS[index]))
                    trial,_,_ = pose_mesh.model(zero_f,zero_a,as_t(x))
                    pairs = detector.groups(detector.find(trial.numpy()))
                    diam = sections.diam(trial)
                    rank = sum(weight*float(cone.penalty(trial,detector.tfaces,pairs[name]))/stats.scales[name]
                               for name,weight in (('shoulder',1.7),('hand_internal',.55),('hand_other',.75)))
                    rank += float(.75*(torch.relu(.90*sections.reference-diam)/7.).square().mean())
                    neighbors.append((rank,x))
                axes = min(neighbors,key=lambda k:k[0])[1]
        second,trace2 = optimize(stats,pose_mesh,detector,sections,axes,rows['direct_wilor']['rmse_px'],1.)
        runs.append(dict(start='roll candidates derived from original Dv3',initial_axial_deg=np.rad2deg(axes).tolist(),
                         best=second[2],history=trace2))
        if second[0]<best[0]:
            selected = second[1]
            best = second
    rows['conical'],final = measurements(selected)
    assert max(rows['conical']['wrist_to_wilor_deg'].values())<.001
    assert np.array_equal(selected[21:23],body[21:23])
    (OUT/'export').mkdir(exist_ok=True)
    obj = OUT/'export'/f'{KEY}_conical_from_dv3_cam3_m.obj'
    final = cone.save_obj(obj,final,faces)
    labels = np.zeros(len(faces),np.uint8)
    for i,name in enumerate(('head',*cone.HANDS),1):
        labels[parts==name]=i
    photos = []
    for i,e in enumerate(src.SIDES):
        path = gate.OUT/'images'/f'{KEY}_{e}.png'
        assert sha(path)==inputs['cases'][KEY]['images'][i]
        photos.append(cv2.imread(str(path)))
    rendered = base.render(KEY,{'Original Dv3':raw,'Direct WiLoR input':initial,'Conical refinement':final},
                           faces,world[0],labels,views,photos,list(map(read,cameras)),{})
    archive = OUT/'video004_09_conical_from_dv3_OBJ.zip'
    with ZipFile(archive,'x',ZIP_DEFLATED) as z:
        z.write(obj,obj.name)
    with ZipFile(archive) as z:
        assert z.namelist()==[obj.name] and z.testzip() is None
        assert sha256(z.read(obj.name)).hexdigest()==sha(obj)
    np.savez_compressed(OUT/f'{KEY}_pose.npz',**pack,joint=selected)
    write(RUN/'evidence/results.json',dict(frame=KEY,body_fits=fits,cameras=inputs['cameras'],
        direct_wilor_obj_sha256=sha(archived),hand_sources=receipts,variants=rows,runs=runs,
        selected_trace_row=best[2],cone_height_m=cone.SIGMA_M,steps=STEPS,axial_caps_deg=AXIAL_CAPS,
        extra_arm_caps_deg=TORSO_ELBOW_ARM_CAP,body_slack_px=SHIFT_SLACK,
        obj=dict(name=obj.name,sha256=sha(obj)),archive=dict(name=archive.name,sha256=sha(archive)),
        **rendered,exit_status=0))


if __name__ == '__main__':
    main()
