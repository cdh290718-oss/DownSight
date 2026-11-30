"""Refine hand and left-arm pose with a bidirectional conical collision field."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT / 'outputs/video004_conical_collision_20261130'
PREVIOUS = RUN.parent / '2026-11-30_video004_collision_arm_fit'
spec = spec_from_file_location('shoulder_collision_fit', PREVIOUS / 'collision_fit.py')
old = module_from_spec(spec)
spec.loader.exec_module(old)
base, balance, prior, proj, gate, src = old.base, old.balance, old.prior, old.proj, old.gate, old.src
read, write, sha, mat, rv = old.read, old.write, old.sha, old.mat, old.rv
from inspect_obj import cuts
KEY = 'v004_09'
SIGMA_M = .0001
FINGER_CAP_DEG = 26.
ARM_CAP_DEG = 11.
WRIST_MOVE_M = .022
PIXEL_SLACK = dict(rmse_px=.9,wrist_rmse_px=1.4)
ARM_IDS = (16,18)
HANDS = ('L_hand','R_hand')


def as_t(x):
    return torch.as_tensor(x,dtype=torch.float64)


def sqnorm(x,dim=-1):
    return (x*x).sum(dim)


def exp_rotation(v):
    a,b,c = v.unbind(-1)
    z = a*0
    cross = torch.stack([z,-c,b,c,z,-a,-b,a,z],dim=-1).reshape(v.shape[:-1]+(3,3))
    theta = torch.linalg.vector_norm(v,dim=-1)
    sine = torch.sinc(theta/torch.pi)[...,None,None]
    cosine = .5*torch.sinc(theta/(2*torch.pi)).square()[...,None,None]
    return torch.eye(3,dtype=v.dtype)+sine*cross+cosine*(cross@cross)


def field(receiving, intruding):
    # SMPLify-X supplement equations (2)–(4). Coordinates and cone height in metres.
    u = receiving[:,1]-receiving[:,0]
    v = receiving[:,2]-receiving[:,0]
    normal = torch.cross(u,v,dim=-1)
    normal_sq = sqnorm(normal).clamp_min(1e-26)
    offset = (sqnorm(u)[:,None]*torch.cross(v,normal,dim=-1) +
              sqnorm(v)[:,None]*torch.cross(normal,u,dim=-1))/(2*normal_sq[:,None])
    normal = normal / normal_sq.sqrt()[:,None]
    radius = torch.linalg.vector_norm(offset,dim=-1).clamp_min(1e-8)
    rel = intruding - (receiving[:,0]+offset)[:,None,:]
    height = (rel*normal[:,None,:]).sum(-1)
    perpendicular = rel-height[:,:,None]*normal[:,None,:]
    ratio = torch.linalg.vector_norm(perpendicular,dim=-1)/(radius[:,None]*(1-height/SIGMA_M)).clamp_min(1e-8)
    clamped = height.clamp(-SIGMA_M,SIGMA_M)
    weight = (.25*(3-2*SIGMA_M) - clamped/(2*SIGMA_M) -
              (1-2*SIGMA_M)*clamped.square()/(4*SIGMA_M**2))
    weight = torch.where(height<=-SIGMA_M,1-SIGMA_M-height,weight)
    weight = torch.where(height<SIGMA_M,weight,0.)
    return (weight*(1-ratio).clamp_min(0.)).square()


def penalty(vertices, faces, pairs):
    if len(pairs)==0:
        return vertices.sum()*0.
    indices = torch.as_tensor(pairs,dtype=torch.long)
    triangles = vertices[faces[indices]]
    a,b = triangles.unbind(1)
    return field(a,b).square().sum()+field(b,a).square().sum()


class Mesh:
    def __init__(self, layer, pose, pack):
        self.rest = as_t((layer.J_regressor@layer.v_template).detach().numpy())
        self.template = as_t(layer.v_template.detach().numpy())
        self.weights = as_t(layer.lbs_weights.detach().numpy())
        self.correctives = as_t(layer.posedirs.detach().numpy())
        self.parents = layer.parents.detach().numpy()
        self.mean = layer.pose_mean.detach().numpy().reshape(-1,3)[25:].astype(float)
        self.pose, self.pack = pose,pack
        self.local = as_t(np.concatenate([np.array([mat(pose[21])@mat(pack['global0'])]),
                                          mat(pose[:21]),np.tile(np.eye(3),(3,1,1)),
                                          mat(pose[23:]+self.mean)]))
        self.root = self.rest[0]+as_t(pose[22])
        self.eye = torch.eye(3,dtype=self.local.dtype)
        _, orient = prior.fk(pose,pack,self.rest.numpy(),self.parents)
        self.left_target = as_t(orient[20])
        self.right_target = as_t(orient[21])
        self.pairwise_offsets = self.rest[1:]-self.rest[self.parents[1:]]

    def forward(self, fingers, arm):
        q = self.local
        local = list(q.unbind())
        if arm is not None:
            rotations = exp_rotation(arm)
            for i,index in enumerate(ARM_IDS):
                local[index] = q[index] @ rotations[i]
        hand_rotation = q[25:] @ exp_rotation(fingers)
        local[25:] = hand_rotation.unbind()
        j, world = [self.root],[q[0]]
        for i,p in enumerate(self.parents[1:],1):
            j.append(j[p]+world[p]@self.pairwise_offsets[i-1])
            if i==20 and arm is not None:
                local[i] = world[p].T @ self.left_target
            world.append(world[p]@local[i])
        joints, world = torch.stack(j),torch.stack(world)
        delta = (torch.stack(local)[1:]-self.eye).reshape(-1)@self.correctives
        posed = self.template+delta.reshape(-1,3)
        translate = joints-(world@self.rest[:,:,None]).squeeze(-1)
        vertex_rot = (self.weights@world.reshape(-1,9)).reshape(-1,3,3)
        vertices = (vertex_rot@posed[:,:,None]).squeeze(-1)+self.weights@translate
        return vertices,joints,torch.stack(local)

    def decode(self, local, moved):
        pose = self.pose.copy()
        result = local.detach().numpy()
        pose[23:] = rv(result[25:])-self.mean
        if moved:
            pose[np.array(ARM_IDS)-1] = rv(result[list(ARM_IDS)])
            pose[19] = rv(result[20])
        return pose


class Detector:
    def __init__(self, faces, parts, shoulder):
        self.faces,self.parts = faces,parts
        self.tfaces = torch.as_tensor(faces,dtype=torch.long)
        self.hand = np.isin(parts,HANDS)
        self.shoulder = shoulder
        self.shoulder_ids = np.flatnonzero(shoulder)

    def find(self, vertices, full=False):
        if full:
            return np.asarray(old.self_intersections(vertices,self.faces),dtype=int).reshape(-1,2)
        triangles = vertices[self.faces]
        low,high = triangles.min(1),triangles.max(1)
        centers = (low+high)*.5
        radii = np.linalg.norm(high-low,axis=1)*.5
        ids = np.flatnonzero(self.hand)
        nearby = cKDTree(centers).query_ball_point(centers[ids],radii[ids]+radii.max())
        left = np.repeat(ids,[len(n) for n in nearby])
        right = np.concatenate(nearby).astype(int)
        admissible = (~self.hand[right] | (left<right)) & (left!=right)
        admissible &= ((low[left]<=high[right]) & (low[right]<=high[left])).all(1)
        left,right = left[admissible],right[admissible]
        apart = ~(self.faces[left,:,None]==self.faces[right,None,:]).any((1,2))
        left,right = left[apart],right[apart]
        a,b = triangles[left],triangles[right]
        hit = cuts(a,b) | cuts(b,a)
        hand_pairs = np.sort(np.column_stack([left[hit],right[hit]]),axis=1)
        shoulder_pairs = np.asarray(old.self_intersections(vertices,self.faces[self.shoulder_ids]),
                                    dtype=int).reshape(-1,2)
        return np.vstack([hand_pairs,self.shoulder_ids[shoulder_pairs]])

    def groups(self, pairs):
        labels = self.parts[pairs]
        hand = np.isin(labels,HANDS)
        internal = hand.all(1) & (labels[:,0]==labels[:,1])
        return {'hand_internal':pairs[internal],
                'hand_other':pairs[hand.any(1)&~internal],
                'shoulder':pairs[self.shoulder[pairs].all(1)]}

    def counts(self,pairs):
        left,right = self.parts[pairs].T
        return dict(total=len(pairs),
            left_hand_internal=int(((left=='L_hand')&(right=='L_hand')).sum()),
            right_hand_internal=int(((left=='R_hand')&(right=='R_hand')).sum()),
            left_hand_left_thigh=int(((left=='L_hand')&(right=='L_thigh') | (right=='L_hand')&(left=='L_thigh')).sum()),
            shoulder=int(self.shoulder[pairs].all(1).sum()),
            hand_other=len(self.groups(pairs)['hand_other']))


class Refine:
    def __init__(self, mesh, detect, fit, original_vertices, original_joints):
        self.mesh,self.detect,self.fit = mesh,detect,fit
        self.joints = original_joints.detach()
        self.indices = [p['native_index'] for p in fit.points]
        self.arm_mask = np.array([p['native_index'] in (16,18,20) for p in fit.points])
        self.transforms = as_t(np.asarray(fit.transforms))
        self.observe = as_t(fit.xy)
        self.valid = torch.as_tensor(fit.valid)
        self.baseline_rmse = self.projection_stats(original_joints)
        groups = detect.groups(detect.find(original_vertices.detach().numpy(),full=True))
        self.scales = {name:max(float(penalty(original_vertices,detect.tfaces,pair)),.05)
                       for name,pair in groups.items()}
        self.base_counts = detect.counts(detect.find(original_vertices.detach().numpy(),full=True))
        local = detect.groups(detect.find(original_vertices.detach().numpy()))
        assert all(np.array_equal(np.unique(pair,axis=0),np.unique(local[name],axis=0))
                   for name,pair in groups.items())

    def project(self,joints):
        xyz = joints[self.indices]
        return torch.stack([camera.world2camera_pytorch(xyz@t[:3,:3].T+t[:3,3])
                            for camera,t in zip(self.fit.cameras,self.transforms)])

    def projection_stats(self,joints):
        uv = self.project(joints)
        err = sqnorm(uv-self.observe)
        wrist = torch.as_tensor(self.fit.groups['wrist'])[None,:]
        return dict(rmse_px=float(err[self.valid].mean().sqrt().detach()),
                    wrist_rmse_px=float(err[self.valid&wrist].mean().sqrt().detach()))

    def iterate(self, fingers0, moved, rounds, weight):
        fingers = fingers0.detach().clone().requires_grad_()
        arm = torch.zeros((2,3),dtype=fingers.dtype,requires_grad=True) if moved else None
        params = [fingers,arm] if moved else [fingers]
        optimizer = torch.optim.Adam(params, lr=.012 if not moved else .007)
        history = []
        best = None
        for step in range(rounds+1):
            vertices,joints,local = self.mesh.forward(fingers,arm)
            faces = self.detect.tfaces
            pairs = self.detect.find(vertices.detach().numpy())
            groups = self.detect.groups(pairs)
            terms = {name:penalty(vertices,faces,p) / self.scales[name] for name,p in groups.items()}
            collision = terms['hand_internal'] + 1.6*terms['hand_other'] + 1.0*terms['shoulder']
            displacement = torch.linalg.vector_norm(joints[20]-self.joints[20])
            # A pose prior plus a joint displacement term preserve the initial fist inside the wrist frame.
            right_rot = self.mesh.right_target
            ref_l = (self.joints[25:40]-self.joints[20]) @ self.mesh.left_target
            ref_r = (self.joints[40:55]-self.joints[21]) @ right_rot
            act_l = (joints[25:40]-joints[20]) @ self.mesh.left_target
            act_r = (joints[40:55]-joints[21]) @ right_rot
            loss = weight*collision+1.2*sqnorm(fingers).mean()
            loss = loss+.15*(sqnorm((act_l-ref_l)/.018).mean()+sqnorm((act_r-ref_r)/.018).mean())
            if moved:
                uv_error = (self.project(joints)-self.observe)[:,self.arm_mask]
                pos = sqnorm(uv_error/10.)[self.valid[:,self.arm_mask]].mean()
                drift = 1.1*(displacement/WRIST_MOVE_M).square()
                loss = loss+.35*pos+drift+12.*torch.relu(displacement/WRIST_MOVE_M-1.).square()+.3*sqnorm(arm).sum()
            with torch.no_grad():
                counts = self.detect.counts(pairs)
                pixels = self.projection_stats(joints)
                allowed = (displacement<=WRIST_MOVE_M+1e-6 and counts['shoulder']<=self.base_counts['shoulder'] and
                           all(pixels[k]<=self.baseline_rmse[k]+slack for k,slack in PIXEL_SLACK.items()))
                # Give an independent strict count priority when the cone-field losses are similar.
                score = float(loss)+.003*(counts['left_hand_internal']+counts['right_hand_internal']+
                                          2*counts['left_hand_left_thigh'])
                if allowed and (best is None or score<best[0]):
                    best = (score, fingers.detach().clone(), None if arm is None else arm.detach().clone(),
                            {**counts, **pixels, 'step':step,'wrist_shift_mm':float(displacement)*1000,
                             'loss':float(loss),'normalized_conical':{k:float(v) for k,v in terms.items()}})
                if step%20==0 or step==rounds:
                    history.append(dict(step=step,loss=float(loss),allowed=bool(allowed),**counts,**pixels))
                    print('left arm' if moved else 'fingers',step,'hand',counts['left_hand_internal'],
                          counts['right_hand_internal'],'hand/thigh',counts['left_hand_left_thigh'],
                          'shoulder',counts['shoulder'],flush=True)
            if step==rounds:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            assert all(p.grad.isfinite().all() for p in params)
            if step==0:
                history[-1]['gradient_norm']=float(sum(sqnorm(p.grad.ravel()) for p in params).sqrt())
            torch.nn.utils.clip_grad_norm_(params,10.)
            optimizer.step()
            with torch.no_grad():
                for p,cap in zip(params,(FINGER_CAP_DEG,ARM_CAP_DEG)):
                    norm = torch.linalg.vector_norm(p,dim=-1,keepdim=True)
                    limit = np.deg2rad(cap)
                    p.mul_(limit/norm.clamp_min(limit))
        assert best is not None
        print('left arm' if moved else 'fingers',weight,best[3],flush=True)
        return best,history


def save_obj(path, mesh, faces):
    with path.open('x') as f:
        f.write(f'# {KEY} conical collision refinement, standard SMPL-X, cam3 metres\n')
        np.savetxt(f,mesh,fmt='v %.9f %.9f %.9f')
        np.savetxt(f,faces+1,fmt='f %d %d %d')
    v,topology = src.load_obj(path)
    assert np.array_equal(faces,topology) and np.max(np.abs(v-mesh))<1e-8
    return v


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cases,fits = gate.inputs()
    case = cases[KEY]
    pack,views = case['pack'],case['views']
    assert not pack['betas'].any()
    original = read(PREVIOUS/'evidence/results.json')
    assert fits==original['body_fits']
    inputs = read(gate.RUN/'evidence/inputs.json')
    variant = original['variants']['locked_wilor']
    model,Camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    proj.RUN = RUN
    pose_path = old.OUT/f'{KEY}_locked_wilor_pose.npz'
    with np.load(pose_path) as z:
        pose = z['joint']
        assert all(np.array_equal(z[k],v) for k,v in pack.items())
    mesh_path = old.OUT/'export'/variant['obj']['name']
    assert sha(mesh_path)==variant['obj']['sha256']
    original_mesh, faces = src.load_obj(mesh_path)
    reference, ref_joints = src.mesh(layer,pose,pack)
    assert np.max(np.abs(reference-original_mesh))<1e-8 and np.array_equal(faces,model.face)
    parts = proj.groups(layer,faces)
    cameras = gate.cameras()
    assert [sha(p) for p in cameras]==original['cameras']==inputs['cameras']
    mesh = Mesh(layer,pose,pack)
    zero = torch.zeros((30,3),dtype=torch.float64)
    vox,joints,_ = mesh.forward(zero,None)
    assert np.max(np.abs(vox.numpy()-original_mesh))<2e-6
    assert np.max(np.abs(joints[:22].numpy()-ref_joints[:22]))<2e-6
    targets = {i:np.asarray(original['target_wrist_rotation'][s]) for i,s in enumerate(src.SIDES)}
    fit = balance.Balance(case,mesh.rest.numpy(),mesh.parents,[Camera(p) for p in cameras],
                          pose,targets,(0,1))
    audit = old.Search(fit,case['body'],pose,mesh.template.numpy(),mesh.rest.numpy(),faces,parts,layer)
    detect = Detector(faces,parts,audit.shoulder_union)
    refine = Refine(mesh,detect,fit,vox,joints)
    poses = {'baseline':pose}
    candidates = {'baseline':(original_mesh,zero,None)}
    stages = {}
    for stage,moved,init in [('fingers',False,zero),('left_arm',True,None)]:
        if init is None:
            init = candidates['fingers'][1]
        best,history = refine.iterate(init,moved,100 if not moved else 120,1.35 if not moved else 2.3)
        _,fingers,arm,stats = best
        vertices,new_joints,local = mesh.forward(fingers,arm)
        result_pose = mesh.decode(local,moved)
        v,j = src.mesh(layer,result_pose,pack)
        assert np.max(np.abs(v-vertices.detach().numpy()))<2e-6
        assert np.max(np.abs(j[:22]-new_joints[:22].detach().numpy()))<2e-6
        candidates[stage] = (v,fingers,arm)
        poses[stage] = result_pose
        stages[stage] = dict(history=history,selected_step=stats,
                             max_finger_rotation_change_deg=float(torch.rad2deg(torch.linalg.vector_norm(fingers,dim=-1)).max()),
                             arm_local_change_deg=None if arm is None else torch.rad2deg(torch.linalg.vector_norm(arm,dim=-1)).tolist())
    result = {}
    (OUT/'export').mkdir(exist_ok=True)
    overlays = {}
    for name,caption in (('baseline','Before conical fit'),('fingers','Fingers refinement'),('left_arm','Fingers and left arm')):
        vertices = candidates[name][0]
        if name!='baseline':
            path = OUT/'export'/f'{KEY}_{name}_conical_cam3_m.obj'
            vertices = save_obj(path,vertices,faces)
            stages[name]['obj'] = dict(name=path.name,sha256=sha(path))
        overlays[caption] = vertices
        j,_ = prior.fk(poses[name],pack,mesh.rest.numpy(),mesh.parents)
        full = detect.find(vertices,full=True)
        group = detect.groups(full)
        atlas = old.crossing_stats(vertices,faces,parts)
        assert atlas['total']==len(full)
        counts = detect.counts(full)
        result[name] = dict(counts=counts,full_pairs=atlas['pairs'],
                            conical_raw={k:float(penalty(as_t(vertices),detect.tfaces,v)) for k,v in group.items()},
                            wrist_shift_mm=(1000*np.linalg.norm(j[[20,21]]-joints[[20,21]].numpy(),axis=1)).tolist(),
                            fit=fit.measure(poses[name]))
        assert max(result[name]['fit']['wrist_target_error_deg'].values())<.001
    assert result['baseline']['counts']['total']==variant['whole_mesh']['total']
    assert result['baseline']['counts']['shoulder']==variant['shoulder']['total']
    assert result['fingers']['wrist_shift_mm'] == [0.,0.] or max(result['fingers']['wrist_shift_mm'])<.001
    np.savez_compressed(OUT/f'{KEY}_conical_pose.npz', **pack, **poses)
    labels = np.zeros(len(faces),np.uint8)
    for i,name in enumerate(('head',*HANDS),1):
        labels[parts==name]=i
    photos = []
    for i,s in enumerate(src.SIDES):
        path = gate.OUT/'images'/f'{KEY}_{s}.png'
        assert sha(path)==inputs['cases'][KEY]['images'][i]
        photos.append(cv2.imread(str(path)))
    _,world = prior.fk(pose,pack,mesh.rest.numpy(),mesh.parents)
    rendered = base.render(KEY,overlays,faces,world[0],labels,views,photos,list(map(read,cameras)),{})
    archive = OUT/'video004_09_conical_collision_OBJ.zip'
    with ZipFile(archive,'x',ZIP_DEFLATED) as z:
        for stage in stages.values():
            n = stage['obj']['name']
            z.write(OUT/'export'/n,n)
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==2
        assert all(sha256(z.read(s['obj']['name'])).hexdigest()==s['obj']['sha256'] for s in stages.values())
    write(RUN/'evidence/results.json',dict(frame=KEY,input_obj_sha256=sha(mesh_path),input_pose_sha256=sha(pose_path),
          source_fits=fits,cameras=inputs['cameras'],variants=result,stages=stages,cone_height_m=SIGMA_M,
          finger_cap_deg=FINGER_CAP_DEG,arm_cap_deg=ARM_CAP_DEG,wrist_translation_cap_m=WRIST_MOVE_M,
          projection_slack_px=PIXEL_SLACK,loss_normalization=refine.scales,
          archive=dict(name=archive.name,sha256=sha(archive)),**rendered,exit_status=0))


if __name__=='__main__':
    main()
