"""D v3 arm refinement before and after native WiLoR attachment."""
import argparse
import sys
from time import monotonic

import cv2
import numpy as np
import torch

from geometry_terms import (ARMS, RUN, OUT, ArmMesh, Hinge, ShoulderSurface, SIDES, as_t, elbow_model,
                            gate, mat, matrix_angle, prior, proj, rv, src, strict_intersections)
from egosmplx_pipeline.io import read, sha, write

sys.path.insert(0,str(RUN.parent/'2026-11-30_video004_v7_network_spine'))
import fit_spine as body_reference

KEYS = tuple(f'v004_{i:02d}' for i in range(1,11))
STEPS = 100
AXIAL_CAP = as_t(np.deg2rad([0.,0.,145.,145.,100.,100.]))
INCREMENT_CAP = as_t(np.deg2rad([12.,12.,22.,22.,25.,25.]))[:,None]
SEED_DEG = (0,-30,30,-60,60,-90,90,-120,120,-145,145)
WEIGHTS = dict(collision=.00012, shape=.012, hinge=.00055)
SLACK = dict(body_px=.95, shoulder_px=1.25, elbow_px=1.25, wrist_px=1.20)
SHAPE_SLACK = dict(stretch_p95_pct=7., compression_p95_pct=7., fold_p95_deg=2.8, new_sharp_edges=3)
ARM_LABELS = ('L_upperarm','R_upperarm','L_forearm','R_forearm')
HAND_LABELS = ('L_hand','R_hand')
ARM_NAMES = ('L_Collar','R_Collar','L_Shoulder','R_Shoulder','L_Elbow','R_Elbow')


class Problem:
    def __init__(self, case, pack, model, camera, cfg, mesh, surface, hinge, controlled):
        self.mesh, self.surface, self.hinge = mesh, surface, hinge
        original = body_reference.prev
        original.base.fit.camera_files = gate.cameras
        self.body = body_reference.TorsoOnly([case['row']],cfg,model,camera)
        self.beta = as_t(pack['betas'])[None]
        self.controlled = controlled
        self.arm_caps = as_t([cfg['absolute_pose_caps_deg'][k] for k in ARM_NAMES])
        self.transforms = as_t(np.asarray(case['views']))
        self.indices = [p['native_index'] for p in case['row']['points']]
        self.xy = as_t([p['xy'] for p in case['row']['points']]).transpose(0,1)
        self.valid = torch.as_tensor([p['valid'] for p in case['row']['points']]).T
        self.masks = {name: self.valid & torch.as_tensor([j in group for j in self.indices])[None]
                      for name,group in [('body',self.indices),('shoulder',(16,17)),('elbow',(18,19)),('wrist',(20,21))]}

    def pixels(self,joints):
        j = joints[self.indices]
        pixels = torch.stack([cam.world2camera_pytorch(j@t[:3,:3].T+t[:3,3])
                              for cam,t in zip(self.body.cameras,self.transforms)])
        distance2 = (pixels-self.xy).square().sum(-1)
        return dict({name+'_px':float(distance2[mask].mean().sqrt()) for name,mask in self.masks.items()},
                    n=int(self.valid.sum()),sum_sq_px=float(distance2[self.valid].sum()))

    def objective(self,vertices,joints,local,world,pairs,with_hinge):
        # D v3's axis-angle prior depends only on the rotation norm.
        norm = matrix_angle(local[1:22][self.body.body_ids])
        zero = torch.zeros_like(norm)
        dtype = self.body.transforms.dtype
        self.body.bodyvar = torch.stack((norm,zero,zero),dim=-1)[None].to(dtype)
        body,feasible,_ = self.body.objective((joints[None].to(dtype),world[15:16].to(dtype),self.beta.to(dtype)))
        shoulder = self.surface.loss(vertices,pairs).sum(0)
        hinge = self.hinge.loss(local,world).sum()
        score = body[0] + WEIGHTS['collision']*shoulder[0] + WEIGHTS['shape']*shoulder[1]
        if with_hinge:
            score = score + WEIGHTS['hinge']*(2.5 if self.controlled else 1.)*hinge
        return score, bool(feasible[0]), dict(dv3=float(body[0].detach()),
             collision=float(shoulder[0].detach()), shape=float(shoulder[1].detach()), hinge=float(hinge.detach()))

    @torch.no_grad()
    def measure(self,mesh_state,pairs,with_hinge):
        v,j,local,world = mesh_state
        score,feasible,cost = self.objective(v,j,local,world,pairs,with_hinge)
        angles, plane = self.hinge.values(local,world)
        arm = self.surface.measure(v,pairs)
        if self.controlled:
            feasible = feasible and bool((torch.rad2deg(matrix_angle(local[list(ARMS)])) <= self.arm_caps+.02).all())
        return dict(loss=float(score), feasible=feasible, terms=cost, pixels=self.pixels(j), shoulder=arm,
                    elbow={s:dict(flexion_deg=float(a[0]), side_bend_deg=float(a[1]), twist_deg=float(a[2]),
                                  hinge_to_stereo_plane_deg=float(torch.rad2deg(p)) if self.hinge.observations[i]['weight']>0 else None)
                           for i,(s,a,p) in enumerate(zip(SIDES,angles,plane))})


def acceptable(candidate, reference):
    if not candidate['feasible']:
        return False
    for k,slack in SLACK.items():
        if candidate['pixels'][k] > reference['pixels'][k] + slack:
            return False
    return all(candidate['shoulder'][s][k] <= reference['shoulder'][s][k]+limit
               for s in SIDES for k,limit in SHAPE_SLACK.items())


def rank(metrics):
    shoulders = metrics['shoulder'].values()
    return metrics['loss'] + .000035*sum(r['deep_count'] for r in shoulders)


@torch.no_grad()
def seed_search(problem, reference, hinge):
    best = torch.zeros(6,dtype=torch.float64)
    zero = torch.zeros((6,3),dtype=torch.float64)
    visited = 0
    for j in (2,3,4,5,2,3):
        options = []
        for a in sorted(set([float(best[j]), *np.deg2rad(SEED_DEG)])):
            trial = best.clone()
            trial[j] = np.clip(a,-float(AXIAL_CAP[j]),float(AXIAL_CAP[j]))
            state = problem.mesh.model(zero,trial)
            data = problem.measure(state,problem.surface.hits(state[0]),hinge)
            visited += 1
            if acceptable(data,reference):
                options.append((rank(data),trial))
        if options:
            best = min(options,key=lambda item:item[0])[1]
    return best,visited


@torch.no_grad()
def hinge_starts(problem):
    """Try a signed shoulder roll inferred from the observed bend plane."""
    zero = torch.zeros((6,3), dtype=torch.float64)
    roll = torch.zeros(6,dtype=torch.float64)
    _, joints, _, world = problem.mesh.model(zero,roll)
    for i,(s,e,_) in enumerate(elbow_model.CHAINS):
        if problem.hinge.observations[i]['weight'] < .05:
            continue
        axis = joints[e]-joints[s]
        axis = axis/axis.norm()
        hinge = world[s]@(problem.hinge.basis[i,:,2]*problem.hinge.sign[i,0])
        observed = problem.hinge.normal[i]
        a,b = [q-axis*(q@axis) for q in (hinge,observed)]
        roll[2+i] = torch.atan2(axis@torch.cross(a,b,dim=0),a@b)
    return roll.clamp(-AXIAL_CAP,AXIAL_CAP)


def optimize(problem, starts, reference, with_hinge, steps):
    picks = []
    traces = []
    for seed in starts:
        angular = torch.zeros((6,3),dtype=torch.float64,requires_grad=True)
        twist = seed.clone().requires_grad_()
        optimizer = torch.optim.Adam([dict(params=angular,lr=.006),dict(params=twist,lr=.020)])
        progress = []
        count = 0
        for step in range(steps+1):
            optimizer.zero_grad(set_to_none=True)
            state = problem.mesh.model(angular,twist)
            if step % 3 == 0 or step==steps or step%5==0:
                hits = problem.surface.hits(state[0])
            objective, feasible, _ = problem.objective(*state,hits,with_hinge)
            if step%5==0 or step==steps:
                data = problem.measure(state,hits,with_hinge)
                if acceptable(data,reference):
                    count += 1
                    if len(picks)<10 or rank(data)<picks[-1][0]:
                        pose = problem.mesh.export(state[2])
                        picks.append((rank(data),pose,len(traces),step))
                        picks.sort(key=lambda x:x[0])
                        picks = picks[:10]
                if step in (0,steps):
                    progress.append(dict(step=step, loss=float(objective.detach()), feasible=feasible,
                                         pixels=data['pixels'], shoulder=data['shoulder']))
            if step==steps:
                break
            objective.backward()
            assert torch.isfinite(angular.grad).all() and torch.isfinite(twist.grad).all()
            if step==0:
                gradient = [float(p.grad.norm()) for p in (angular,twist)]
            torch.nn.utils.clip_grad_norm_((angular,twist),2.)
            for i, group in enumerate(optimizer.param_groups):
                group['lr'] = (.006,.020)[i] * (1. if step < steps*.7 else .25)
            optimizer.step()
            with torch.no_grad():
                norm = torch.linalg.vector_norm(angular,dim=1,keepdim=True)
                angular.mul_(INCREMENT_CAP/torch.maximum(norm,INCREMENT_CAP))
                twist.clamp_(-AXIAL_CAP,AXIAL_CAP)
        traces.append(dict(seed_deg=torch.rad2deg(seed).tolist(), first_gradient_norm=gradient,
                           acceptable_checkpoints=count, endpoints=progress))
    assert picks
    best = picks[0]
    return best[1],dict(start=best[2],step=best[3],traces=traces),picks


def full_counts(vertices, faces, parts):
    hits = np.asarray(strict_intersections(vertices,faces),dtype=int).reshape(-1,2)
    tags = parts[hits]
    hands = np.isin(tags,HAND_LABELS)
    internal = hands.all(1) & (tags[:,0]==tags[:,1])
    return dict(total=len(hits), hand_internal=int(internal.sum()),
                hand_external=int((hands.any(1)&~internal).sum()))


def run_frame(key, smoke, controlled):
    started = monotonic()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cases, commits = gate.inputs()
    case = cases[key]
    pose,pack = case['body'],case['pack']
    assert not pack['betas'].any()
    _,_,cfg,baseline_src = body_reference.load_baseline()
    camera_files = gate.cameras()
    assert baseline_src['cameras'] == [sha(c) for c in camera_files]
    model, Camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    cameras = [Camera(p) for p in camera_files]
    src.OUT = gate.OUT
    faces = np.asarray(model.face,np.int32)
    parts = proj.groups(layer,faces)
    template = layer.v_template.detach().numpy()
    rest = (layer.J_regressor@layer.v_template).detach().numpy().astype(float)
    parents = layer.parents.numpy()
    base_vertices,joints = src.mesh(layer,pose,pack)
    surface = ShoulderSurface(faces,parts,template,rest,base_vertices)
    hinge = Hinge(rest,case['row']['points'],cameras,case['views'])
    means = layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral = np.zeros((53,3),np.float32)
    neutral[23:] = -means
    _,rest_hand = src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    samples = read(gate.RUN/'evidence/hands.json')['samples'][key]
    detections = gate.receipts_for_attachment(key,samples)
    zero6 = torch.zeros(6,dtype=torch.float64)
    zero = torch.zeros((6,3),dtype=torch.float64)

    def attach(body):
        _,world = prior.fk(body,pack,rest,parents)
        native,receipts = src.attach(body,layer,means,rest_hand,case['views'],detections,key,world)
        _,orient = prior.fk(native,pack,rest,parents)
        targets = {i:orient[20+i] for i,side in enumerate(SIDES) if samples[side]['status']=='WiLoR'}
        return native,receipts,targets

    def make(body,targets):
        mesh = ArmMesh(layer,body,pack,targets)
        return Problem(case,pack,model,Camera,cfg,mesh,surface,hinge,controlled)

    def measure(body, targets, cross=True):
        problem = make(body,targets)
        state = problem.mesh.model(zero,zero6)
        v,j = src.mesh(layer,body,pack)
        assert np.max(np.abs(state[0].numpy()-v))<3e-6
        assert np.max(np.abs(state[1][:22].numpy()-j[:22]))<3e-6
        data = problem.measure(state,surface.hits(as_t(v)),True)
        _,world = prior.fk(body,pack,rest,parents)
        data['wrist_angle_to_wilor_deg'] = {SIDES[i]:prior.angle(world[20+i]@target.T) for i,target in targets.items()}
        if cross:
            data['whole_mesh'] = full_counts(v,faces,parts)
        return data

    body_problem = make(pose,{})
    original = measure(pose,{})
    if key=='v004_09':
        assert sum(row['count'] for row in original['shoulder'].values())==169
    previous_direct,previous_receipts,previous_targets = attach(pose)
    archive = read(gate.RUN/'evidence/results.json')['cases'][key]
    source_mesh = gate.OUT/'export'/archive['obj']['name']
    assert sha(source_mesh)==archive['obj']['sha256']
    points,topology = src.load_obj(source_mesh)
    assert np.array_equal(topology,faces) and np.max(np.abs(points-src.mesh(layer,previous_direct,pack)[0]))<1e-8
    prior_direct = measure(previous_direct,previous_targets)
    assert original['feasible'] and prior_direct['feasible']
    seed0,count0 = seed_search(body_problem,original,False)
    seed1,count1 = seed_search(body_problem,original,True)
    starts = [zero6,seed0]
    if not torch.equal(seed0,seed1):
        starts.append(seed1)
    if controlled:
        signed = hinge_starts(body_problem)
        if signed.norm()>1e-8:
            starts.extend([signed*.55,signed])
    steps = 12 if smoke else STEPS
    nohinge,trace_nohinge,_ = optimize(body_problem,starts,original,False,steps)
    corrected,trace_body,_ = optimize(body_problem,starts,original,True,steps)
    body_data = measure(corrected,{})
    native,receipts,targets = attach(corrected)
    assert set(targets)==set(previous_targets)
    for i in targets:
        assert prior.angle(targets[i]@previous_targets[i].T)<.001
    inserted = measure(native,targets)
    # The original direct mesh is a last fallback. The new stage uses the
    # corrected body and applies the same geometry losses during WiLoR fitting.
    hand_problem = make(native,targets)
    fraction = 1.
    if controlled and not acceptable(inserted,prior_direct):
        body_ids = np.asarray(ARMS)-1
        before = mat(pose[body_ids])
        change = rv(before.transpose(0,2,1)@mat(corrected[body_ids]))
        for trial_fraction in (.75,.50,.25):
            partial = pose.copy().astype(float)
            partial[body_ids] = rv(before@mat(trial_fraction*change))
            guess,_,_ = attach(partial)
            candidate = measure(guess,targets,cross=False)
            if acceptable(candidate,prior_direct):
                fraction = trial_fraction
                native = guess
                inserted = measure(native,targets)
                hand_problem = make(native,targets)
                break
    hand_starts = [zero6]
    seed_hand,count_hand = seed_search(hand_problem,prior_direct,True)
    if not torch.equal(seed_hand,zero6):
        hand_starts.append(seed_hand)
    if not acceptable(inserted,prior_direct):
        hand_problem = make(previous_direct,targets)
        hand_starts = [zero6]
        hand_fallback = True
        fraction = 0.
    else:
        hand_fallback = False
    if controlled:
        signed = hinge_starts(hand_problem)
        if signed.norm()>1e-8:
            hand_starts.append(signed)
    final,trace_hand,options = optimize(hand_problem,hand_starts,prior_direct,True,steps)
    final_data = measure(final,targets)
    if controlled:
        for _,candidate,start,step in options:
            data = measure(candidate,targets)
            if all(data['whole_mesh'][k] <= prior_direct['whole_mesh'][k]
                   for k in ('hand_external','hand_internal')):
                final,final_data = candidate,data
                trace_hand.update(start=start,step=step,used_original_fallback=False)
                break
        else:
            final,final_data = previous_direct,prior_direct
            trace_hand.update(start=None,step=None,used_original_fallback=True)
    assert max(final_data['wrist_angle_to_wilor_deg'].values(),default=0.)<.001
    assert np.array_equal(final[23:],native[23:]) or hand_fallback or trace_hand.get('used_original_fallback')
    missing = sorted(set(range(2))-set(targets))
    for i in missing:
        baseline = previous_direct if hand_fallback or trace_hand.get('used_original_fallback') else native
        assert np.allclose(final[19+i],baseline[19+i],atol=1e-6)
    for candidate in (nohinge,corrected,final):
        fixed = np.ones(23,dtype=bool)
        fixed[np.array((*ARMS,20,21))-1] = False
        assert np.array_equal(candidate[:23][fixed],pose[:23][fixed])
    variants = dict(original=original, body_without_hinge=measure(nohinge,{}), body_with_hinge=body_data,
                    wilor_direct=prior_direct, corrected_wilor_direct=inserted, final=final_data)
    poses = dict(original=pose, body_without_hinge=nohinge, body_with_hinge=corrected,
                 wilor_direct=previous_direct, corrected_wilor_direct=native, final=final, **pack)
    paths = OUT/('smoke' if smoke else ('controlled' if controlled else 'fit'))
    paths.mkdir(exist_ok=True)
    path = paths/f'{key}.npz'
    with path.open('xb') as f:
        np.savez_compressed(f,**poses)
    destination = paths/f'{key}.json'
    write(destination,dict(pair=key,variants=variants,hinge_stereo=hinge.observations,
          hand_sources=receipts, missing_hand_sides=[SIDES[i] for i in missing], hand_fallback=hand_fallback,
          controlled=controlled, hand_body_fraction=fraction,
          inputs=dict(baseline=baseline_src, body_fits=commits, direct_obj=archive['obj']['sha256']),
          candidate_search=dict(body_nohinge=count0,body_hinge=count1,hand=count_hand),
          optimization=dict(body_without_hinge=trace_nohinge,body_with_hinge=trace_body,final=trace_hand),
          steps=steps, pose_sha256=sha(path), elapsed_seconds=monotonic()-started, exit_status=0))
    print(key, 'shoulder counts', {k:sum(side['count'] for side in rows['shoulder'].values()) for k,rows in variants.items()}, flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pair',choices=KEYS)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--controlled',action='store_true')
    args = parser.parse_args()
    run_frame(args.pair,args.smoke,args.controlled)
