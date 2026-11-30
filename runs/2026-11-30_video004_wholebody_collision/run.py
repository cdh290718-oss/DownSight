"""Framewise candidate refinement and whole-mesh collision audit for Video 004."""
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import sys

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT/'outputs/video004_wholebody_collision_20261130'
PREVIOUS = RUN.parent/'2026-11-30_video004_collision_arm_fit'
spec = spec_from_file_location('preferred_arm_collision_fit',PREVIOUS/'collision_fit.py')
old = module_from_spec(spec)
spec.loader.exec_module(old)
base, balance, prior, proj, gate, src = old.base, old.balance, old.prior, old.proj, old.gate, old.src
read, write, sha, mat, rv = old.read, old.write, old.sha, old.mat, old.rv
from inspect_obj import cuts

KEYS = tuple(f'v004_{i:02d}' for i in range(1,11))
HANDS = ('L_hand','R_hand')
LEGS = ('L_thigh','R_thigh','L_shin','R_shin')
FEET = ('L_foot','R_foot')
TARGETS = ('shoulder','other_arm','hand_internal','hand_external','legs','feet')
SLACK = dict(rmse_px=1.15,wrist_rmse_px=2.3,leg_rmse_px=1.65)
FINGER_CAP_DEG = 27.
FOOT_CAP_DEG = 17.
LEG_CAP_DEG = 21.


def depth_proxy(mesh, faces, pairs):
    if len(pairs)==0:
        return np.zeros(0)
    a,b = mesh[faces[pairs]].transpose(1,0,2,3)
    def depth(source, receiver):
        n = np.cross(receiver[:,1]-receiver[:,0],receiver[:,2]-receiver[:,0])
        n /= np.linalg.norm(n,axis=1)[:,None].clip(min=1e-12)
        s = np.einsum('nki,ni->nk',source-receiver[:,:1],n)
        return np.maximum(np.minimum(s.max(1),-s.min(1)),0.)
    return 1000*np.minimum(depth(a,b),depth(b,a))


class Check:
    def __init__(self, faces, parts, shoulder, component):
        self.faces,self.parts,self.shoulder,self.component = faces,parts,shoulder,component
        self.hand = np.isin(parts,HANDS)
        self.active_arm = np.isin(parts,('L_upperarm','R_upperarm','L_forearm','R_forearm')) | shoulder
        self.legs = np.isin(parts,LEGS+FEET)
        self.head = parts=='head'
        self.queries = {'hand':self.hand,'legs':self.legs,'hand_move':self.hand|self.active_arm}

    def pairs(self, vertices, group=None):
        if group is None:
            return np.asarray(old.self_intersections(vertices,self.faces),dtype=int).reshape(-1,2)
        # Only query faces the active joints can directly move. Whole-mesh audit
        # separately evaluates the selected candidate at every stage.
        query = self.queries[group]
        f = self.faces
        triangles = vertices[f]
        low,high = triangles.min(1),triangles.max(1)
        center = (low+high)*.5
        radius = np.linalg.norm(high-low,axis=1)*.5
        ids = np.flatnonzero(query)
        neighbors = cKDTree(center).query_ball_point(center[ids],radius[ids]+radius.max())
        a = np.repeat(ids,[len(x) for x in neighbors])
        b = np.concatenate(neighbors).astype(int)
        keep = (~query[b] | (a<b)) & (a!=b)
        keep &= ((low[a]<=high[b])&(low[b]<=high[a])).all(1)
        a,b = a[keep],b[keep]
        apart = ~(f[a,:,None]==f[b,None,:]).any((1,2))
        a,b = a[apart],b[apart]
        p,q = triangles[a],triangles[b]
        hit = cuts(p,q) | cuts(q,p)
        return np.sort(np.column_stack((a[hit],b[hit])),axis=1)

    def category(self, pairs):
        sides = self.parts[pairs]
        hand = self.hand[pairs]
        head = self.head[pairs].all(1)
        eyes = (self.component[pairs]!=0).any(1)
        within = hand.all(1) & (sides[:,0]==sides[:,1])
        shoulder = self.shoulder[pairs].all(1)
        arm = self.active_arm[pairs].all(1) & ~shoulder
        foot = np.isin(sides,FEET)
        leg = self.legs[pairs]
        names = np.full(len(pairs),'other',dtype='<U20')
        names[leg.any(1)] = 'legs'
        names[foot.all(1)&(sides[:,0]==sides[:,1])] = 'feet'
        names[arm] = 'other_arm'
        names[shoulder] = 'shoulder'
        names[hand.any(1)] = 'hand_external'
        names[within] = 'hand_internal'
        names[head] = 'head_other'
        names[head&eyes] = 'eye_mesh'
        return names

    def measure(self, mesh, group=None):
        pairs = self.pairs(mesh,group)
        names,depth = self.category(pairs),depth_proxy(mesh,self.faces,pairs)
        counts = {name:int((names==name).sum()) for name in (*TARGETS,'eye_mesh','head_other','other')}
        values = {name:float(depth[names==name].sum()) for name in counts}
        return dict(total=len(pairs),counts=counts,depth_mm=values,
            pairs=dict(Counter(' / '.join(sorted((self.parts[i],self.parts[j]))) for i,j in pairs))
            if group is None else {})


def metric_positions(fit,joints):
    uv,depth = fit.observations(joints)
    if (depth[:,fit.valid.any(axis=0)]<prior.MIN_DEPTH_M).any():
        return None
    e2 = np.sum((uv-fit.xy)**2,axis=2)
    def rms(mask):
        return float(np.sqrt(e2[mask].mean()))
    wrist = fit.groups['wrist'][None,:]
    leg = np.array([p['native_index'] in (1,2,4,5,7,8) for p in fit.points])[None,:]
    return dict(rmse_px=rms(fit.valid),wrist_rmse_px=rms(fit.valid&wrist),
                leg_rmse_px=rms(fit.valid&leg),n_2d=int(fit.valid.sum()),
                squared_px=float(e2[fit.valid].sum()),views_px=uv.tolist())


def selected_key(data, region):
    c,d = data['collision']['counts'],data['collision']['depth_mm']
    groups = {'hand':('hand_internal','hand_external'),
              'hand_move':('hand_external','hand_internal','shoulder','other_arm'),
              'legs':('legs','feet','hand_external')}[region]
    gain = sum(.13*c[k]+.26*d[k] for k in groups)
    q=data['position']
    return gain + .8*q['rmse_px'] + .25*q['wrist_rmse_px'] + .25*q['leg_rmse_px'] + data['pose_penalty']


def accept(candidate, anchor, baseline, mode):
    a,b = candidate['collision']['counts'],anchor['collision']['counts']
    if not all(candidate['position'][k]<=baseline['position'][k]+v for k,v in SLACK.items()):
        return False
    if a['shoulder']>b['shoulder'] or a['other_arm']>b['other_arm']:
        return False
    if mode=='legs' and a['hand_internal']+a['hand_external']>b['hand_internal']+b['hand_external']:
        return False
    if mode!='legs' and a['legs']+a['feet']>b['legs']+b['feet']:
        return False
    return sum(a[k] for k in TARGETS) <= sum(b[k] for k in TARGETS)


def attach_wrist(fit,pose):
    """Maintain available camera-frame orientations after changing a parent joint."""
    return fit.attach_targets(pose)[0]


def amend(pose,indices,axis,angle,means=None):
    p=pose.copy()
    origin = pose[indices] if means is None else pose[indices]+means[indices-23]
    result = rv(mat(origin)@mat(np.deg2rad(angle)*axis))
    p[indices] = result if means is None else result-means[indices-23]
    return p


def relative_degrees(before,after):
    return np.rad2deg(np.linalg.norm(rv(np.swapaxes(mat(before),-2,-1)@mat(after)),axis=-1))


class Refine:
    def __init__(self, layer, fit, body, native, check, means, source_hands, backoff):
        self.layer,self.fit,self.check = layer,fit,check
        self.body,self.native,self.means = body,native,means
        self.source_hands = source_hands
        self.backoff = backoff
        self.fingers = native[23:]+means

    def evaluate(self,pose,group=None):
        v,j = src.mesh(self.layer,pose,self.fit.pack)
        pos = metric_positions(self.fit,j)
        if pos is None:
            return None
        return dict(position=pos, collision=self.check.measure(v,group),pose_penalty=0.),pose,v

    def trial(self,pose,group,anchor,baseline):
        item = self.evaluate(pose,group)
        if item is None:
            return None
        q,_,_ = item
        if not all(q['position'][k]<=baseline['position'][k]+v for k,v in SLACK.items()):
            return None
        fp = relative_degrees(self.fingers,pose[23:]+self.means)
        if fp.max()>FINGER_CAP_DEG:
            return None
        j,_ = prior.fk(pose,self.fit.pack,self.fit.rest,self.fit.parents)
        j0,_ = prior.fk(anchor[1],self.fit.pack,self.fit.rest,self.fit.parents)
        if group=='hand_move' and np.linalg.norm(j[20:22]-j0[20:22],axis=1).max()>.028:
            return None
        if group=='legs':
            if relative_degrees(anchor[1][[6,7,9,10]],pose[[6,7,9,10]]).max()>FOOT_CAP_DEG:
                return None
            if relative_degrees(anchor[1][[0,1,3,4]],pose[[0,1,3,4]]).max()>LEG_CAP_DEG:
                return None
            if np.linalg.norm(j[[10,11]]-j0[[10,11]],axis=1).max()>.035:
                return None
        q['pose_penalty'] = float(.08*fp.mean()+.028*relative_degrees(anchor[1][:21],pose[:21]).sum())
        return item

    def choose(self, current, option, group, anchor, baseline, audit_counter):
        if option is None:
            return current
        audit_counter['tested'] += 1
        candidate = self.trial(option,group,anchor,baseline)
        if candidate is None or selected_key(candidate[0],group) >= selected_key(current[0],group)-1e-8:
            return current
        return candidate

    def hand_groups(self,pose,side):
        start=23+15*side
        exact = self.check.pairs(src.mesh(self.layer,pose,self.fit.pack)[0],'hand')
        ids = np.unique(exact[self.check.parts[exact]==HANDS[side]])
        skin = self.layer.lbs_weights.numpy()
        dom = skin[self.check.faces[ids]].sum(1)[:,25+15*side:40+15*side]
        votes = dom.sum(0)
        joints = np.argsort(votes)[-5:][::-1]
        return [np.arange(start+i,start+i+3) for i in range(0,15,3)] + [np.array([start+j]) for j in joints if votes[j]>0]

    def hands(self,anchor,baseline,tracker):
        if not any(anchor[0]['collision']['counts'][k] for k in ('hand_internal','hand_external')):
            return anchor
        current = self.evaluate(anchor[1],'hand')
        for step in (10.,5.,2.5):
            for side,s in enumerate(src.SIDES):
                if self.source_hands[s]['status']!='WiLoR':
                    continue
                for indices in self.hand_groups(current[1],side):
                    # Paired hinge changes along a digit retain the grasp better than
                    # an isolated large joint perturbation.
                    origin = current
                    for axis in np.eye(3):
                        for direction in (-1,1):
                            p = amend(origin[1],indices,axis,step*direction,self.means)
                            current = self.choose(current,p,'hand',anchor,baseline,tracker)
        return self.finalize(current,anchor,baseline,'hand',tracker)

    def hand_move(self,anchor,baseline,shoulder_solver,tracker):
        counts = anchor[0]['collision']['counts']
        if not counts['hand_external']:
            return anchor
        current = self.evaluate(anchor[1],'hand_move')
        for step in (10.,5.,2.5):
            for i in range(2):
                if not any(HANDS[i] in pair and pair!=f'{HANDS[i]} / {HANDS[i]}'
                           for pair in anchor[0]['collision']['pairs']):
                    continue
                origin = current
                for d in (-2*step,-step,step,2*step):
                    x = shoulder_solver.elbow_swivel(origin[1],i,d,True)
                    if x is None:
                        continue
                    p,_ = shoulder_solver.state(x,True)
                    p[23:] = origin[1][23:]
                    if i not in self.fit.targets:
                        p[19+i]=self.body[19+i]
                    current = self.choose(current,p,'hand_move',anchor,baseline,tracker)
                for j in (13+i,16+i,18+i):
                    for axis in np.eye(3):
                        for d in (-step,step):
                            p = attach_wrist(self.fit,amend(current[1],np.array([j-1]),axis,d))
                            current = self.choose(current,p,'hand_move',anchor,baseline,tracker)
        return self.finalize(current,anchor,baseline,'hand_move',tracker)

    def legs(self,anchor,baseline,tracker):
        counts = anchor[0]['collision']['counts']
        if not counts['legs'] and not counts['feet']:
            return anchor
        current = self.evaluate(anchor[1],'legs')
        for step in (8.,4.,2.):
            ids = (1,2,4,5,7,8,10,11) if counts['legs'] else (7,8,10,11)
            for joint in ids:
                origin = current
                for axis in np.eye(3):
                    for sign in (-1,1):
                        p = amend(origin[1],np.array([joint-1]),axis,step*sign)
                        current = self.choose(current,p,'legs',anchor,baseline,tracker)
            if counts['legs']:
                for side in range(2):
                    # Rotate thigh and shank about the hip-ankle line, holding the ankle
                    # center and its global rotation while the knee plane changes.
                    origin = current
                    hip,knee,ankle = 1+side,4+side,7+side
                    j,w = prior.fk(origin[1],self.fit.pack,self.fit.rest,self.fit.parents)
                    axis = balance.audit.unit(j[ankle]-j[hip])
                    for sign in (-1,1):
                        turn = mat(np.deg2rad(step*sign)*axis)
                        p = origin[1].copy()
                        p[hip-1] = rv(w[self.fit.parents[hip]].T @ turn @ w[hip])
                        p[ankle-1] = rv((turn @ w[knee]).T @ w[ankle])
                        current = self.choose(current,p,'legs',anchor,baseline,tracker)
        return self.finalize(current,anchor,baseline,'legs',tracker)

    def finalize(self,candidate,anchor,baseline,group,tracker):
        original = anchor[1]
        if not self.backoff:
            full,pose,v = self.evaluate(candidate[1])
            if accept(full,anchor[0],baseline,group):
                tracker['accepted'] = not np.array_equal(pose,original)
                return full,pose,v
            tracker['rejected_at_full_mesh'] = True
            return anchor
        offset = np.zeros_like(original)
        offset[23:] = self.means
        indices = np.flatnonzero(np.any(candidate[1]!=original,axis=1))
        if not len(indices):
            return anchor
        start,end = mat(original[indices]+offset[indices]),mat(candidate[1][indices]+offset[indices])
        delta = rv(np.swapaxes(start,-1,-2)@end)
        for fraction in (1.,.75,.5,.25):
            pose = original.copy()
            pose[indices] = rv(start@mat(fraction*delta))-offset[indices]
            pose = attach_wrist(self.fit,pose)
            full,pose,v = self.evaluate(pose)
            if accept(full,anchor[0],baseline,group) and selected_key(full,group) < selected_key(anchor[0],group)-1e-8:
                tracker['accepted'] = not np.array_equal(pose,original)
                tracker['fraction'] = fraction
                return full,pose,v
        tracker['rejected_at_full_mesh'] = True
        return anchor


def render(frame, inputs, fit, arrays, output_rows, faces, parts, world):
    labels = np.zeros(len(faces),np.uint8)
    for i,name in enumerate(('head',*HANDS),1):
        labels[parts==name]=i
    photos = []
    cameras = gate.cameras()
    for i,eye in enumerate(src.SIDES):
        p = gate.OUT/'images'/f'{frame}_{eye}.png'
        assert sha(p)==inputs['cases'][frame]['images'][i]
        photos.append(cv2.imread(str(p)))
    return base.render(frame,dict(zip(output_rows,arrays)),faces,world[0],labels,
                       fit.transforms,photos,list(map(read,cameras)),{})


def mesh_file(path,vertices,faces):
    with path.open('w') as f:
        f.write('# Video 004 whole-body collision search, standard SMPL-X, cam3 metres\n')
        np.savetxt(f,vertices,fmt='v %.9f %.9f %.9f')
        np.savetxt(f,faces+1,fmt='f %d %d %d')
    verified, top = src.load_obj(path)
    assert np.array_equal(top,faces) and np.max(np.abs(verified-vertices))<1e-8
    return verified


def run_frame(key, backoff):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cases,fits = gate.inputs()
    archived = read(PREVIOUS/'evidence/results.json')
    assert archived['body_fits']==fits
    case = cases[key]
    body,pack,views = case['body'],case['pack'],case['views']
    inputs = read(gate.RUN/'evidence/inputs.json')
    samples = read(gate.RUN/'evidence/hands.json')['samples'][key]
    direct_data = read(gate.RUN/'evidence/results.json')['cases'][key]
    model,Camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    proj.RUN,src.OUT = RUN,gate.OUT
    faces = np.asarray(model.face,np.int32)
    parts = proj.groups(layer,faces)
    rest = (layer.J_regressor@layer.v_template).numpy().astype(float)
    template = layer.v_template.numpy().astype(float)
    parents = layer.parents.numpy()
    means = layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral = np.zeros((53,3),np.float32)
    neutral[23:] = -means
    _,rest_hand = src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    _,world = prior.fk(body,pack,rest,parents)
    native,receipts = src.attach(body,layer,means,rest_hand,views,
                                  gate.receipts_for_attachment(key,samples),key,world)
    _,hand_world = prior.fk(native,pack,rest,parents)
    targets = {i:hand_world[20+i] for i,s in enumerate(src.SIDES) if samples[s]['status']=='WiLoR'}
    camera_paths = gate.cameras()
    assert [sha(p) for p in camera_paths]==inputs['cameras']==archived['cameras']
    supported = tuple(targets)
    fit = balance.Balance(case,rest,parents,[Camera(p) for p in camera_paths],native,targets,supported)
    arm_solver = old.Search(fit,body,native,template,rest,faces,parts,layer)
    a,b=np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]).T
    n,labels=connected_components(coo_matrix((np.ones(len(a)),(a,b)),shape=(len(template),)*2).tocsr(),directed=False)
    counts=np.bincount(labels)
    assert n==3 and list(sorted(counts))==[546,546,9383]
    comp=labels[faces[:,0]]!=counts.argmax()
    checker=Check(faces,parts,arm_solver.shoulder_union,comp)
    refiner=Refine(layer,fit,body,native,checker,means,samples,backoff)
    direct = refiner.evaluate(native)
    assert direct is not None
    before = direct[0]
    path = gate.OUT/'export'/direct_data['obj']['name']
    assert sha(path)==direct_data['obj']['sha256']
    old_vertices,top = src.load_obj(path)
    assert np.array_equal(top,faces) and np.max(np.abs(old_vertices-direct[2]))<1e-8
    print(key,'baseline',before['collision']['counts'],flush=True)
    if key=='v004_09':
        pose_path=old.OUT/f'{key}_locked_wilor_pose.npz'
        with np.load(pose_path) as f:
            shoulder_pose=f['joint']
        arms=refiner.evaluate(shoulder_pose)
        expected=archived['variants']['locked_wilor']
        assert arms[0]['collision']['counts']['shoulder']==expected['shoulder']['total']
        assert arms[0]['collision']['total']==expected['whole_mesh']['total']
        shoulder_receipt=dict(reused_pose_sha256=sha(pose_path),evaluated=0,accepted=True)
    else:
        v0,j0=src.mesh(layer,body,pack)
        arm_solver.baseline = arm_solver.measure(body,j0,v0)
        reference={s:{k:v['equivalent_diameter_mm'] for k,v in item['sections'].items()}
                   for s,item in arm_solver.baseline['arms'].items()}
        zero=np.zeros(len(arm_solver.cap))
        initials=[zero]
        for u,e in ((35.,0.),(-35.,0.),(65.,-40.),(-65.,40.)):
            p=np.zeros((8,3))
            for i in range(2):
                p[2+i]=np.deg2rad(u*(2*i-1))*fit.limb_axes[16+i]
                p[4+i]=np.deg2rad(e*(2*i-1))*fit.axes[i]
            initials.append(p.ravel())
        starts=[*initials,arm_solver.seed_fit(zero,True,1.)]
        starts.extend(arm_solver.seed_fit(x,True,.35) for x in initials[-2:])
        history,n_eval=arm_solver.run(starts,True,reference)
        candidates = [direct]
        for item in history:
            p = item[2].copy()
            for i in set(range(2))-set(targets):
                p[19+i]=body[19+i]
            candidates.append(refiner.evaluate(p))
        valid=[r for r in candidates if r is not None and
               all(r[0]['position'][k]<=before['position'][k]+v for k,v in SLACK.items()) and
               r[0]['collision']['counts']['shoulder']<=before['collision']['counts']['shoulder']]
        def arm_rank(item):
            return selected_key(item[0],'hand_move') + .24*item[0]['collision']['counts']['shoulder']
        arms=min(valid,key=arm_rank)
        shoulder_receipt=dict(evaluated=n_eval,accepted=not np.array_equal(arms[1],native))
    print(key,'after shoulder',arms[0]['collision']['counts'],flush=True)
    state=arms
    snapshots={}
    for stage in ('hand','hand_move','legs'):
        tracker=dict(tested=0,accepted=False,rejected_at_full_mesh=False,
            affected_before=state[0]['collision']['counts'])
        if stage=='hand':
            state=refiner.hands(state,before,tracker)
        elif stage=='hand_move':
            state=refiner.hand_move(state,before,arm_solver,tracker)
        else:
            state=refiner.legs(state,before,tracker)
        tracker['affected_after']=state[0]['collision']['counts']
        snapshots[stage]=tracker
        print(key,stage,tracker,flush=True)
    final,pose,mesh=state
    _,wv=prior.fk(pose,pack,rest,parents)
    errors={src.SIDES[i]:prior.angle(wv[20+i]@R.T) for i,R in targets.items()}
    assert all(e<.001 for e in errors.values())
    for i in set(range(2))-set(targets):
        assert np.array_equal(pose[19+i],body[19+i])
        assert np.array_equal(pose[23+15*i:38+15*i],body[23+15*i:38+15*i])
    assert all(final['position'][k]<=before['position'][k]+v for k,v in SLACK.items())
    (OUT/'export').mkdir(parents=True,exist_ok=True)
    obj=OUT/'export'/f'{key}_wholebody_collision_cam3_m.obj'
    mesh=mesh_file(obj,mesh,faces)
    metrics=checker.measure(mesh)
    assert metrics['counts']==final['collision']['counts']
    rendered=render(key,inputs,fit,(old_vertices,arms[2],mesh),
                    ('Direct WiLoR input','Shoulder fit','Whole-body fit'),faces,parts,world)
    np.savez_compressed(OUT/f'{key}_pose.npz',**pack,joint=pose)
    revised=dict(frame=key,before=before,after_shoulder=arms[0],final=final,
          shoulders=shoulder_receipt,stages=snapshots,body_fits=fits,
          wrist_to_wilor_deg=errors,wrist_sources=receipts,
          max_finger_change_deg=float(relative_degrees(native[23:]+means,pose[23:]+means).max()),
          max_leg_change_deg=float(relative_degrees(arms[1][[0,1,3,4,6,7,9,10]],pose[[0,1,3,4,6,7,9,10]]).max()),
          input_obj_sha256=sha(path),obj=dict(name=obj.name,sha256=sha(obj)),**rendered,exit_status=0)
    output=RUN/'evidence/cases'
    output.mkdir(exist_ok=True)
    write(output/f'{key}.json',revised)
    print(key,'success',final['collision']['counts'],flush=True)


def aggregate():
    results={key:read(RUN/'evidence/cases'/f'{key}.json') for key in KEYS}
    assert all(r['exit_status']==0 for r in results.values())
    archive=OUT/'video004_10_wholebody_collision_OBJ.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for row in results.values():
            n=row['obj']['name']
            z.write(OUT/'export'/n,n)
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==10
        assert all(sha256(z.read(r['obj']['name'])).hexdigest()==r['obj']['sha256'] for r in results.values())
    summary={}
    for stage in ('before','after_shoulder','final'):
        rows=[r[stage] for r in results.values()]
        summary[stage]={'counts':{k:sum(v['collision']['counts'][k] for v in rows) for k in rows[0]['collision']['counts']},
                        'total':sum(v['collision']['total'] for v in rows),
                        'rmse_px':float(np.sqrt(sum(v['position']['squared_px'] for v in rows)/sum(v['position']['n_2d'] for v in rows)))}
    write(RUN/'evidence/results.json',dict(frames=list(results),summary=summary,
          archive=dict(name=archive.name,sha256=sha(archive)),projection_slack_px=SLACK,
          max_finger_change_deg=FINGER_CAP_DEG,max_foot_change_deg=FOOT_CAP_DEG,
          max_hip_knee_change_deg=LEG_CAP_DEG,exit_status=0))


if __name__=='__main__':
    key=sys.argv[1]
    if key=='aggregate':
        aggregate()
    else:
        assert key in KEYS
        run_frame(key,'--single-check' not in sys.argv[2:])
