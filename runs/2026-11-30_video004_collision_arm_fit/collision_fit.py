"""Refit both arm chains using stereo positions and measured shoulder collisions."""
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
from scipy.optimize import least_squares
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT / 'outputs/video004_collision_arm_fit_20261130'
PREVIOUS = RUN.parent / '2026-11-30_video004_free_elbows'
spec = spec_from_file_location('previous_arm_solver', PREVIOUS / 'free_elbows.py')
free = module_from_spec(spec)
spec.loader.exec_module(free)
base, balance, prior, proj, gate, src = free.base, free.balance, free.prior, free.proj, free.gate, free.src
read, write, sha, mat, rv = free.read, free.write, free.sha, free.mat, free.rv
audit = free.audit
self_intersections = balance.skin.self_intersections
KEY = 'v004_09'
JOINTS = free.JOINTS
RADIUS_M = .17
CAPS_DEG = (36., 36., 145., 145., 165., 165., 90., 90.)
BODY_SLACK_PX = 2.
ARM_SLACK_PX = 3.5
STEPS_DEG = (18., 9., 4.)


def crossing_stats(mesh, faces, parts):
    pairs = np.asarray(self_intersections(mesh, faces), dtype=int).reshape(-1,2)
    if not len(pairs):
        return dict(total=0, pairs={}, depth_proxy_sum_mm=0., depth_proxy_max_mm=0.)
    a,b = mesh[faces[pairs]].transpose(1,0,2,3)
    def straddle(triangle, plane):
        normal = np.cross(plane[:,1]-plane[:,0], plane[:,2]-plane[:,0])
        normal /= np.linalg.norm(normal,axis=1)[:,None].clip(min=1e-12)
        signed = np.einsum('nij,nj->ni',triangle-plane[:,:1],normal)
        return np.maximum(np.minimum(signed.max(1),-signed.min(1)),0.)
    depth = 1000*np.minimum(straddle(a,b),straddle(b,a))
    groups = Counter(' / '.join(sorted((parts[i],parts[j]))) for i,j in pairs)
    return dict(total=len(pairs),pairs=dict(groups),depth_proxy_sum_mm=float(depth.sum()),
                depth_proxy_max_mm=float(depth.max()))


class Search:
    def __init__(self, fit, body, native, template, rest, faces, parts, layer):
        self.fit, self.body, self.native = fit, body, native
        self.faces, self.parts, self.layer = faces, parts, layer
        self.ids = np.r_[JOINTS,[20,21]] - 1
        self.rot = mat(body[self.ids])
        self.cap = np.deg2rad(np.repeat(CAPS_DEG,3))
        self.arm_points = np.array([p['native_index'] in (16,17,18,19,20,21) for p in fit.points])
        self.wrist_points = np.array([p['native_index'] in (20,21) for p in fit.points])
        self.elbow_points = np.array([p['native_index'] in (18,19) for p in fit.points])
        near_shoulder = np.zeros(len(template),bool)
        self.cuts = {}
        for i,s in enumerate(src.SIDES):
            near = np.linalg.norm(template-rest[16+i],axis=1)<RADIUS_M
            near_shoulder |= near
            length = np.linalg.norm(rest[20+i]-rest[18+i])*1000
            self.cuts[s] = [audit.section(template,faces,rest[20+i],fit.axes[i],d) for d in (-length,0.)]
        self.shoulder_union = near_shoulder[faces].all(1) & np.isin(parts,('trunk','L_upperarm','R_upperarm'))
        self.arm_regions = balance.regions(fit,template,layer.lbs_weights.numpy(),faces)

    def state(self, x, exact):
        pose = self.native.copy().astype(float)
        pose[self.ids] = rv(self.rot @ mat(x.reshape(-1,3)))
        if exact:
            return self.fit.attach_targets(pose)
        return pose, prior.fk(pose,self.fit.pack,self.fit.rest,self.fit.parents)[0]

    def encode(self, pose, exact):
        x = rv(np.swapaxes(self.rot,-2,-1) @ mat(pose[self.ids])).ravel()
        if exact:
            x[-6:] = 0.
        return np.clip(x,-.997*self.cap,.997*self.cap)

    def coupled_roll(self, pose, joint, child, delta, exact):
        _, world = prior.fk(pose,self.fit.pack,self.fit.rest,self.fit.parents)
        axis = balance.audit.unit(self.fit.rest[child]-self.fit.rest[joint])
        target = world[joint] @ mat(np.deg2rad(delta)*axis)
        change = pose.copy()
        change[joint-1] = rv(world[self.fit.parents[joint]].T @ target)
        change[child-1] = rv(target.T @ world[child])
        return self.bounded_encoding(change,exact)

    def elbow_swivel(self, pose, side, delta, exact):
        joints,world = prior.fk(pose,self.fit.pack,self.fit.rest,self.fit.parents)
        shoulder,elbow,wrist = (16+side,18+side,20+side)
        axis = balance.audit.unit(joints[wrist]-joints[shoulder])
        turn = mat(np.deg2rad(delta)*axis)
        change = pose.copy()
        change[shoulder-1] = rv(world[self.fit.parents[shoulder]].T @ turn @ world[shoulder])
        change[wrist-1] = rv((turn @ world[elbow]).T @ world[wrist])
        return self.bounded_encoding(change,exact)

    def bounded_encoding(self,pose,exact):
        raw = rv(np.swapaxes(self.rot,-2,-1) @ mat(pose[self.ids])).ravel()
        n = len(raw)-6 if exact else len(raw)
        if (np.abs(raw[:n]) >= .997*self.cap[:n]).any():
            return None
        return self.encode(pose,exact)

    def seed_fit(self, initial, exact, elbow_weight):
        n = len(initial)-6 if exact else len(initial)
        def cost(x):
            full = np.r_[x,np.zeros(len(initial)-len(x))]
            pose,j = self.state(full,exact)
            uv,depth = self.fit.observations(j)
            w = np.ones(len(self.fit.points))
            w[self.elbow_points] = elbow_weight
            w[self.wrist_points] = 1.6
            ori = full.reshape(-1,3)
            regularizer = (np.array([6.,6.,3.,3.,3.,3.,5.,5.])[:,None]*ori).ravel()
            return np.r_[((uv-self.fit.xy)*np.sqrt(w)[None,:,None])[self.fit.valid].ravel(),
                         regularizer, 1e4*np.maximum(prior.MIN_DEPTH_M-depth[:,self.fit.valid.any(axis=0)],0.).ravel()]
        trial = least_squares(cost,initial[:n],bounds=(-self.cap[:n],self.cap[:n]),
                              max_nfev=100,gtol=1e-6,ftol=1e-6,xtol=1e-6)
        return np.r_[trial.x,np.zeros(len(initial)-n)]

    def landmark_metrics(self, pose, j):
        uv,depth = self.fit.observations(j)
        if (depth[:,self.fit.valid.any(axis=0)]<prior.MIN_DEPTH_M).any():
            return None
        error = np.linalg.norm(uv-self.fit.xy,axis=-1)
        def rms(mask):
            return float(np.sqrt(np.mean(error[self.fit.valid & mask[None,:]]**2)))
        return dict(rmse_px=rms(np.ones(len(self.fit.points),bool)), arm_rmse_px=rms(self.arm_points),
                    wrist_rmse_px=rms(self.wrist_points), elbow_rmse_px=rms(self.elbow_points),
                    views_px=uv.tolist())

    def measure(self, pose, joints, mesh, include_full=False):
        positions = self.landmark_metrics(pose,joints)
        if positions is None:
            return None
        mask = self.shoulder_union
        result = dict(landmarks=positions,
                      shoulder=crossing_stats(mesh,self.faces[mask],self.parts[mask]),
                      arms={s:dict(sections={name:audit.metrics(audit.contour(mesh, cut))
                                              for name,cut in zip(('elbow','wrist'),self.cuts[s])})
                            for s in src.SIDES})
        _,world = prior.fk(pose,self.fit.pack,self.fit.rest,self.fit.parents)
        result['wrist_to_wilor_deg'] = {src.SIDES[i]:prior.angle(world[20+i]@t.T) for i,t in self.fit.targets.items()}
        if include_full:
            whole = crossing_stats(mesh,self.faces,self.parts)
            result['whole_mesh'] = whole
            result['arm_regions'] = {s:crossing_stats(mesh,region['faces'], np.full(len(region['faces']),s))
                                     for s,region in self.arm_regions.items()}
        return result

    def loss(self, row, reference, collision_scale):
        position = row['landmarks']
        depth = row['shoulder']['depth_proxy_sum_mm']
        count = row['shoulder']['total']
        deficit = sum(max(.88*reference[s][joint]-value['equivalent_diameter_mm'],0.)
                      for s,group in row['arms'].items() for joint,value in group['sections'].items())
        over = max(position['rmse_px']-self.baseline['landmarks']['rmse_px']-BODY_SLACK_PX,0.)
        arm_over = max(position['arm_rmse_px']-self.baseline['landmarks']['arm_rmse_px']-ARM_SLACK_PX,0.)
        return (position['rmse_px'] + .55*position['arm_rmse_px'] + .45*position['wrist_rmse_px'] +
                collision_scale*(.125*count + .13*depth) + .38*deficit + 5.*over**2 + 4.*arm_over**2)

    def run(self, seeds, exact, reference):
        evaluations = 0
        history = []
        def evaluate(x, weight):
            nonlocal evaluations
            x = np.clip(x,-.999*self.cap,.999*self.cap)
            pose,joints = self.state(x,exact)
            vertices,_ = src.mesh(self.layer,pose,self.fit.pack)
            data = self.measure(pose,joints,vertices)
            evaluations += 1
            if data is None:
                return None
            data['score'] = self.loss(data,reference,weight)
            return data,x,pose,vertices
        for weight in (1.,2.):
            initial = [evaluate(s,weight) for s in seeds]
            initial = [q for q in initial if q is not None]
            assert initial
            choice = min(initial,key=lambda q:q[0]['score'])
            # Pair each roll with the inverse change at the next joint. This lets the
            # surface move while retaining elbow, wrist center and palm orientation.
            for start, child in ((18,20),(16,18),(13,16)):
                limit = 33 if start==13 else 145
                for i in range(2):
                    anchor = choice
                    for delta in np.arange(-limit,limit+1,11 if start==13 else 18):
                        x = self.coupled_roll(anchor[2],start+i,child+i,delta,exact)
                        if x is not None:
                            test = evaluate(x,weight)
                            if test is not None and test[0]['score'] < choice[0]['score']:
                                choice = test
            for i in range(2):
                anchor = choice
                for delta in (-42.,-30.,-20.,-10.,10.,20.,30.,42.):
                    x = self.elbow_swivel(anchor[2],i,delta,exact)
                    if x is not None:
                        test = evaluate(x,weight)
                        if test is not None and test[0]['score'] < choice[0]['score']:
                            choice = test
            # Search native local-coordinate perturbations around the best position-fitted seed.
            # Alternate coarse and fine steps so large roll changes are available without moving
            # an entire joint chain by an equivalent translation.
            axes = np.eye(len(choice[1]))[:18 if exact else 24]
            for step in STEPS_DEG:
                for axis in axes:
                    for sign in (-1,1):
                        test = evaluate(choice[1]+np.deg2rad(sign*step)*axis,weight)
                        if test is not None and test[0]['score'] < choice[0]['score']:
                            choice = test
            history.append(choice)
            seeds = [*seeds,choice[1]]
            print('exact',exact,'weight',weight,'evaluations',evaluations,'shoulder',choice[0]['shoulder'],
                  'landmarks', {k:round(v,2) for k,v in choice[0]['landmarks'].items() if isinstance(v,float)},
                  'angle',choice[0]['wrist_to_wilor_deg'],flush=True)
        return history,evaluations


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cases,fits = gate.inputs()
    case = cases[KEY]
    body,pack,views = case['body'],case['pack'],case['views']
    archived = read(RUN.parent/'2026-11-30_video004_dv3_shoulder_audit/evidence/results.json')
    assert archived['body_fits']==fits
    inputs = read(gate.RUN/'evidence/inputs.json')
    hands = read(gate.RUN/'evidence/hands.json')['samples'][KEY]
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
    base_j,base_world = prior.fk(body,pack,rest,parents)
    native,receipts = src.attach(body,layer,means,rest_hand,views,gate.receipts_for_attachment(KEY,hands),KEY,base_world)
    _,native_world = prior.fk(native,pack,rest,parents)
    targets = {i:native_world[20+i] for i in (0,1)}
    camera_paths = gate.cameras()
    assert [sha(p) for p in camera_paths] == inputs['cameras']
    fit = balance.Balance(case,rest,parents,[Camera(p) for p in camera_paths],native,targets,(0,1))
    search = Search(fit,body,native,template,rest,faces,parts,layer)
    before,model_joints = src.mesh(layer,body,pack)
    assert np.max(np.abs(base_j-model_joints[:22]))<2e-6
    baseline = search.measure(body,base_j,before,include_full=True)
    assert baseline['shoulder']['total']==archived['shoulder_intersections']['dv3']['total']
    assert baseline['shoulder']['pairs']==archived['shoulder_intersections']['dv3']['pairs']
    search.baseline = baseline
    reference = {s:{k:v['equivalent_diameter_mm'] for k,v in r['sections'].items()}
                 for s,r in baseline['arms'].items()}

    # Both branches receive the same D v3 and anatomical roll seeds.
    zero = np.zeros(len(search.cap))
    initials = [zero]
    for u,e in ((35.,0.),(-35.,0.),(65.,-40.),(-65.,40.)):
        v = np.zeros((8,3))
        for i in range(2):
            v[i+2] = np.deg2rad(u*(2*i-1))*fit.limb_axes[16+i]
            v[i+4] = np.deg2rad(e*(2*i-1))*fit.axes[i]
        initials.append(v.ravel())
    (OUT/'export').mkdir(exist_ok=True)
    records = {}
    meshes = {'Original Dv3':before}
    for caption,exact in (('Free wrist',False),('WiLoR wrist',True)):
        seeds = [*initials,search.seed_fit(zero,exact,1.)]
        seeds.extend(search.seed_fit(x,exact,.35) for x in initials[-2:])
        history,n = search.run(seeds,exact,reference)
        valid = [q for q in history if q[0]['landmarks']['rmse_px']<=baseline['landmarks']['rmse_px']+BODY_SLACK_PX
                 and q[0]['landmarks']['arm_rmse_px']<=baseline['landmarks']['arm_rmse_px']+ARM_SLACK_PX]
        best,x,pose,mesh = min(valid or history,key=lambda q:search.loss(q[0],reference,1.))
        joints,_ = prior.fk(pose,pack,rest,parents)
        selected = search.measure(pose,joints,mesh,include_full=True)
        if exact:
            assert max(selected['wrist_to_wilor_deg'].values())<.001
        assert np.array_equal(native[23:],pose[23:])
        assert np.array_equal(np.delete(pose,search.ids,axis=0),np.delete(native,search.ids,axis=0))
        assert np.max(np.abs(np.linalg.norm(joints[[16,17,18,19]]-joints[[18,19,20,21]],axis=1)-
                             np.linalg.norm(base_j[[16,17,18,19]]-base_j[[18,19,20,21]],axis=1)))<1e-8
        name = 'locked_wilor' if exact else 'free_wrist'
        path = OUT/'export'/f'{KEY}_{name}_cam3_m.obj'
        with path.open('x') as f:
            f.write(f'# {KEY} {name} standard SMPL-X, cam3 metres\n')
            np.savetxt(f,mesh,fmt='v %.9f %.9f %.9f')
            np.savetxt(f,faces+1,fmt='f %d %d %d')
        loaded,topology = src.load_obj(path)
        assert np.array_equal(topology,faces) and np.max(np.abs(loaded-mesh))<1e-8
        meshes[caption] = loaded
        _,world = prior.fk(pose,pack,rest,parents)
        selected.update(bounded_candidate=bool(valid),candidates_evaluated=n,
            elbow_shift_mm=(1000*np.linalg.norm(joints[[18,19]]-base_j[[18,19]],axis=1)).tolist(),
            wrist_shift_mm=(1000*np.linalg.norm(joints[[20,21]]-base_j[[20,21]],axis=1)).tolist(),
            joint_local_delta_deg={src.JOINT_NAMES[j]:prior.angle(mat(pose[j-1])@mat(body[j-1]).T)
                                   for j in (*JOINTS,20,21)},
            camera_wrist_rotations={s:world[20+i].tolist() for i,s in enumerate(src.SIDES)},
            obj=dict(name=path.name,sha256=sha(path)),
            collision_weight_candidates=[entry[0] for entry in history])
        records[name] = selected
        np.savez_compressed(OUT/f'{KEY}_{name}_pose.npz',**pack,joint=pose)
    labels = np.zeros(len(faces),np.uint8)
    for i,part in enumerate(('head','L_hand','R_hand'),1):
        labels[parts==part]=i
    photos = []
    for i,eye in enumerate(src.SIDES):
        path = gate.OUT/'images'/f'{KEY}_{eye}.png'
        assert sha(path)==inputs['cases'][KEY]['images'][i]
        photos.append(cv2.imread(str(path)))
    rendered = base.render(KEY,meshes,faces,base_world[0],labels,views,photos,list(map(read,camera_paths)),{})
    archive = OUT/'video004_09_collision_arm_fit_OBJ.zip'
    with ZipFile(archive,'x',ZIP_DEFLATED) as z:
        for row in records.values():
            n = row['obj']['name']
            z.write(OUT/'export'/n,n)
    with ZipFile(archive) as z:
        assert len(z.namelist())==2 and z.testzip() is None
        assert all(sha256(z.read(r['obj']['name'])).hexdigest()==r['obj']['sha256'] for r in records.values())
    write(RUN/'evidence/results.json',dict(frame=KEY,body_fits=fits,cameras=inputs['cameras'],hands=receipts,
        baseline=baseline,variants=records,caps_deg_per_component=CAPS_DEG,steps_deg=STEPS_DEG,
        shoulder_template_radius_m=RADIUS_M,body_slack_px=BODY_SLACK_PX,arm_slack_px=ARM_SLACK_PX,
        target_wrist_rotation={s:targets[i].tolist() for i,s in enumerate(src.SIDES)},
        archive=dict(name=archive.name,sha256=sha(archive)),**rendered,exit_status=0))


if __name__ == '__main__':
    main()
