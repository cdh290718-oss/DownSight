"""Allow shoulder-driven elbow motion and evaluate the actual standard SMPL-X cross sections."""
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
OUT = ROOT / 'outputs/video004_free_elbows_20261130'
BASELINE = RUN.parent / '2026-11-30_video004_standard_skinning'
spec = spec_from_file_location('baseline_skin_comparison', BASELINE / 'skin_compare.py')
base = module_from_spec(spec)
spec.loader.exec_module(base)
position, staged, balance, prior = base.position, base.staged, base.balance, base.prior
proj, gate, src, audit = base.proj, base.gate, base.src, base.audit
read, sha, write, mat = base.read, base.sha, base.write, base.mat
rv = src.rv
KEY = 'v004_09'
JOINTS = np.array([13, 14, 16, 17, 18, 19])
JOINT_CAPS = np.array([32., 32., 115., 115., 150., 150.])
POSE_WEIGHTS = np.array([8., 8., 5., 5., 4., 4.])
ELBOW_WEIGHTS = (1., .25, .06, 0.)
SURFACE_WEIGHTS = (2., 5., 9.)
WRIST_WEIGHT = 2.7
MIN_DIAMETER_RATIO = .97
BODY_SLACK_PX = 3.
WRIST_SLACK_PX = 1.5


class LocalSkin:
    """Compute only the vertices used by the section metric, with native SMPL-X LBS."""
    def __init__(self, layer, template, rest, cuts):
        ids = np.unique(np.concatenate([index for a,b,_ in cuts for index in (a,b)]))
        self.ids = ids
        index = np.full(len(template), -1)
        index[ids] = np.arange(len(ids))
        self.cuts = [(index[a], index[b], t) for a,b,t in cuts]
        self.template = template[ids]
        self.rest = rest
        self.parents = layer.parents.numpy()
        self.weights = layer.lbs_weights.numpy()[ids].astype(float)
        self.correctives = layer.posedirs.numpy().reshape(486,-1,3)[:,ids].astype(float).reshape(486,-1)
        self.hand_means = layer.pose_mean.numpy().reshape(-1,3)[25:].astype(float)

    def vertices(self, pose, pack):
        rotations = np.concatenate([np.array([mat(pose[21]) @ mat(pack['global0'])]),
                                    mat(pose[:21]), np.tile(np.eye(3),(3,1,1)),
                                    mat(pose[23:] + self.hand_means)])
        world = [rotations[0]]
        joints = [self.rest[0] + pose[22]]
        for i, parent in enumerate(self.parents[1:], 1):
            joints.append(joints[parent] + world[parent] @ (self.rest[i] - self.rest[parent]))
            world.append(world[parent] @ rotations[i])
        world = np.array(world)
        translation = np.array(joints) - np.einsum('nij,nj->ni', world, self.rest)
        correctives = (rotations[1:]-np.eye(3)).ravel() @ self.correctives
        posed = self.template + correctives.reshape(-1,3)
        return np.einsum('vij,vj->vi', (self.weights @ world.reshape(-1,9)).reshape(-1,3,3), posed) + self.weights @ translation

    def diameters(self, mesh):
        diameters = []
        for a,b,t in self.cuts:
            points = mesh[a]*(1-t) + mesh[b]*t
            points -= points.mean(0)
            area = np.linalg.norm(np.cross(points,np.roll(points,-1,axis=0)).sum(0))*.5
            diameters.append(2000*np.sqrt(area/np.pi))
        return np.array(diameters)


class FreeElbows:
    def __init__(self, fit, old, local_skin, reference):
        self.fit = fit
        self.old = old
        self.skin = local_skin
        self.joint_rotations = mat(old[JOINTS - 1])
        self.reference_diameter = local_skin.diameters(reference[local_skin.ids])
        self.elbows = np.array([p['native_index'] in (18,19) for p in fit.points])
        self.wrists = np.array([p['native_index'] in (20,21) for p in fit.points])
        self.shoulders = fit.groups['shoulder']

    def state(self, x):
        pose = self.old.copy()
        pose[JOINTS-1] = rv(self.joint_rotations @ mat(x.reshape(-1,3)))
        return self.fit.attach_targets(pose)

    def residual(self, x, elbow_weight, surface_weight):
        pose,joints = self.state(x)
        uv,depth = self.fit.observations(joints)
        error = uv - self.fit.xy
        weights = np.ones(len(self.fit.points))
        weights[self.shoulders] = .75
        weights[self.wrists] = WRIST_WEIGHT
        weights[self.elbows] = elbow_weight
        errors = np.sqrt(weights)[None,:,None] * error
        diameter = self.skin.diameters(self.skin.vertices(pose,self.fit.pack))
        deficiency = np.maximum(MIN_DIAMETER_RATIO * self.reference_diameter-diameter,0.)
        # Sample both elbow and wrist, including neighboring material sections.
        strain = surface_weight * deficiency / 5.
        roll = []
        for i in self.fit.sides:
            twist,swing = balance.split_rotation(mat(pose[19+i]) @ self.fit.base_local[19+i].T,self.fit.axes[i])
            roll.extend((3 * twist, 4 * np.linalg.norm(swing),
                         16 * max(abs(twist)-np.deg2rad(42.),0.),
                         12 * max(np.linalg.norm(swing)-np.deg2rad(60.),0.)))
        return np.r_[errors[self.fit.valid].ravel(),(POSE_WEIGHTS[:,None]*x.reshape(-1,3)).ravel(),
                     strain, roll, 8000*np.maximum(prior.MIN_DEPTH_M-depth[:,self.fit.valid.any(axis=0)],0.).ravel()]

    def solve(self, elbow_weight, surface_weight, seeds):
        limit = np.deg2rad(np.repeat(JOINT_CAPS,3))
        return [least_squares(self.residual,np.clip(seed,-.999*limit,.999*limit),
                              args=(elbow_weight,surface_weight),bounds=(-limit,limit),
                              max_nfev=135,ftol=1e-6,gtol=1e-6,xtol=1e-6) for seed in seeds]


def take_metrics(fit, pose, mesh, reference, masks, solver, base_joints):
    score = balance.evaluate(fit,mesh,pose,reference,masks)
    joints,_ = prior.fk(pose,fit.pack,fit.rest,fit.parents)
    detected, projected = fit.xy,fit.observations(joints)[0]
    err = np.linalg.norm(projected-detected,axis=-1)
    score.update(diameters_mm=solver.skin.diameters(mesh[solver.skin.ids]).tolist(),
                 positions_m=joints.tolist(),
                 elbow_rmse_px=float(np.sqrt(np.mean(err[:,solver.elbows][fit.valid[:,solver.elbows]]**2))),
                 elbow_shift_mm=(1000*np.linalg.norm(joints[[18,19]]-base_joints[[18,19]],axis=1)).tolist(),
                 by_eye_error_px={p['name']:err[:,i].tolist() for i,p in enumerate(fit.points)
                                  if p['native_index'] in (18,19,20,21)})
    return score


def rank(item, reference):
    surface = item['surface']
    deficit = sum(max(reference[side]['sections'][joint]['equivalent_diameter_mm']*.92-
                      surface[side]['sections'][joint]['equivalent_diameter_mm'],0.)
                  for side in surface for joint in ('elbow','wrist'))
    strain = sum(max(arm['edges']['twist_ramp']['stretch_p95_pct']-18.,0.) for arm in surface.values())
    return (.7*deficit + .28*strain + .055*sum(arm['local_intersections'] for arm in surface.values())
            + 1.2*item['landmarks']['rmse_px'] + .8*item['landmarks']['wrist_rmse_px']
            + .05*sum(item['elbow_shift_mm']))


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cases,fits = gate.inputs()
    case = cases[KEY]
    body,pack,views = case['body'],case['pack'],case['views']
    assert not pack['betas'].any()
    source = read(BASELINE/'evidence/results.json')
    source = source['cases'][KEY]
    pos_data = read(Path(position.__file__).parent/'evidence/results.json')
    inputs = read(gate.RUN/'evidence/inputs.json')
    hand_samples = read(gate.RUN/'evidence/hands.json')['samples'][KEY]
    fallback = read(prior.ANGLE/'evidence/results.json')['cases'][KEY]
    model,Camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    src.OUT,proj.RUN = gate.OUT,RUN
    template = layer.v_template.numpy().astype(float)
    rest = (layer.J_regressor@layer.v_template).numpy().astype(float)
    weights,parents = layer.lbs_weights.numpy().astype(float),layer.parents.numpy()
    faces = np.asarray(model.face,np.int32)
    means = layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral = np.zeros((53,3),np.float32)
    neutral[23:] = -means
    _,rest_hand = src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    _,body_world = prior.fk(body,pack,rest,parents)
    native,receipts = src.attach(body,layer,means,rest_hand,views,
                                  gate.receipts_for_attachment(KEY,hand_samples),KEY,body_world)
    _,native_world = prior.fk(native,pack,rest,parents)
    targets = {i:native_world[20+i] for i in (0,1)}
    assert all(r['source']!='D v3' for r in receipts.values())
    cameras = gate.cameras()
    assert [sha(p) for p in cameras] == inputs['cameras'] == pos_data['cameras']
    fit = balance.Balance(case,rest,parents,[Camera(p) for p in cameras],native,targets,(0,1))
    pose_path = position.OUT/f'{KEY}_pose.npz'
    assert sha(pose_path) == source['pose_sha256']
    with np.load(pose_path) as archive:
        old_pose = archive['joint']
    paths = {'Standard before':base.OUT/'export'/source['obj']['name'],
             'Custom reference':position.OUT/'export'/pos_data['obj']['name'],
             'Metric reference':prior.PREVIOUS/fallback['obj']['name']}
    expected = [source['obj']['sha256'],pos_data['obj']['sha256'],fallback['obj']['sha256']]
    assert [sha(p) for p in paths.values()] == expected
    meshes = {}
    for name,path in paths.items():
        mesh,topology = src.load_obj(path)
        assert np.array_equal(topology,faces)
        meshes[name] = mesh
    before,reference = meshes['Standard before'],meshes['Metric reference']
    old_vertices,old_joints = src.mesh(layer,old_pose,pack)
    assert np.max(np.abs(old_vertices-before))<1e-8
    cuts,labels = [],[]
    for i,side in enumerate(src.SIDES):
        length = np.linalg.norm(rest[20+i]-rest[18+i])*1000
        for name,offset in (('elbow',-length),('forearm near elbow',-length+27.),
                            ('forearm near wrist',-30.),('wrist',0.)):
            cuts.append(audit.section(template,faces,rest[20+i],fit.axes[i],offset))
            labels.append(f'{side} {name}')
    local_skin = LocalSkin(layer,template,rest,cuts)
    assert np.max(np.abs(local_skin.vertices(old_pose,pack)-before[local_skin.ids]))<2e-6
    solver = FreeElbows(fit,old_pose,local_skin,meshes['Custom reference'])
    masks = balance.regions(fit,template,weights,faces)
    original = take_metrics(fit,old_pose,before,reference,masks,solver,old_joints)
    target_metrics = balance.geometry(meshes['Custom reference'],reference,masks)
    zero = np.zeros(len(JOINTS)*3)
    roll_seed = zero.copy().reshape(-1,3)
    for i in range(2):
        direction = np.sign(fit.angles(old_pose)[src.SIDES[i]]['forearm_twist_deg'])
        roll_seed[2+i] = direction*np.deg2rad(33.)*fit.limb_axes[16+i]
        roll_seed[4+i] = -direction*np.deg2rad(33.)*fit.axes[i]
    roll_seed = roll_seed.ravel()
    entries = []
    settings = [(elbow,surface) for elbow in ELBOW_WEIGHTS for surface in SURFACE_WEIGHTS]
    for elbow,surface in settings:
        seeds = [zero,roll_seed] if elbow in (1.,.06) else [zero]
        for trial in solver.solve(elbow,surface,seeds):
            if trial.status < 0 or not np.isfinite(trial.cost):
                continue
            pose,joints = solver.state(trial.x)
            if (fit.observations(joints)[1][:,fit.valid.any(axis=0)]<prior.MIN_DEPTH_M).any():
                continue
            mesh,native_joints = src.mesh(layer,pose,pack)
            assert np.max(np.abs(local_skin.vertices(pose,pack)-mesh[local_skin.ids]))<2e-6
            assert np.max(np.abs(native_joints[:22]-joints))<2e-6
            q = take_metrics(fit,pose,mesh,reference,masks,solver,old_joints)
            q.update(elbow_observation_weight=elbow,surface_weight=surface,solver_status=int(trial.status),
                     evaluations=int(trial.nfev),objective=float(2*trial.cost),rank=rank(q,target_metrics))
            entries.append((q,pose,mesh))
            print(elbow,surface,'elbow',np.round(q['elbow_shift_mm'],1).tolist(),
                  'diam',[(side,*[round(state['sections'][j]['equivalent_diameter_mm'],1) for j in ('elbow','wrist')],
                         state['local_intersections']) for side,state in q['surface'].items()],
                  'rmse',round(q['landmarks']['rmse_px'],2),round(q['landmarks']['wrist_rmse_px'],2),
                  'elbow rmse',round(q['elbow_rmse_px'],2),'rank',round(q['rank'],2),flush=True)
    assert entries
    within = [x for x in entries if x[0]['elbow_observation_weight']>0 and
              x[0]['landmarks']['rmse_px'] <= original['landmarks']['rmse_px']+BODY_SLACK_PX and
              x[0]['landmarks']['wrist_rmse_px'] <= original['landmarks']['wrist_rmse_px']+WRIST_SLACK_PX]
    chosen,pose,mesh = min(within or entries,key=lambda x:x[0]['rank'])
    chosen['within_projection_slack'] = bool(within)
    assert max(chosen['landmarks']['wrist_target_error_deg'].values())<.001
    assert np.array_equal(old_pose[23:],pose[23:])
    assert np.max(np.abs(np.delete(old_pose-pose, list(JOINTS-1)+[19,20], axis=0)))==0.
    (OUT/'export').mkdir(exist_ok=True)
    obj = OUT/'export'/f'{KEY}_free_elbows_smplx_cam3_m.obj'
    with obj.open('x') as file:
        file.write(f'# {KEY} free elbow fit, standard SMPL-X skinning in cam3, metres\n')
        np.savetxt(file,mesh,fmt='v %.9f %.9f %.9f')
        np.savetxt(file,faces+1,fmt='f %d %d %d')
    mesh,topology = src.load_obj(obj)
    assert np.array_equal(topology,faces) and np.max(np.abs(mesh-src.mesh(layer,pose,pack)[0]))<1e-8
    parts = proj.groups(layer,faces)
    colors = np.zeros(len(faces),np.uint8)
    for i,part in enumerate(('head','L_hand','R_hand'),1):
        colors[parts==part]=i
    photos = []
    for i,eye in enumerate(src.SIDES):
        path = gate.OUT/'images'/f'{KEY}_{eye}.png'
        assert sha(path)==inputs['cases'][KEY]['images'][i]
        photos.append(cv2.imread(str(path)))
    rendered = base.render(KEY,{'Previous standard':before,'Free elbows standard':mesh},
                           faces,body_world[0],colors,views,photos,list(map(read,cameras)),{})
    archive = OUT/'video004_09_free_elbows_OBJ.zip'
    with ZipFile(archive,'x',ZIP_DEFLATED) as z:
        z.write(obj,obj.name)
    with ZipFile(archive) as z:
        assert z.namelist()==[obj.name] and z.testzip() is None
        assert sha256(z.read(obj.name)).hexdigest()==sha(obj)
    np.savez_compressed(OUT/f'{KEY}_pose.npz',**pack,joint=pose)
    print('selected',chosen['elbow_observation_weight'],chosen['surface_weight'],chosen['rank'],flush=True)
    write(RUN/'evidence/results.json',dict(frame=KEY,source_obj_sha256=sha(paths['Standard before']),
          source_pose_sha256=sha(pose_path),settings=settings,joint_delta_component_bounds_deg=JOINT_CAPS.tolist(),
          sample_sections=labels,reference_diameters_mm=solver.reference_diameter.tolist(),
          minimum_diameter_fraction=MIN_DIAMETER_RATIO,body_slack_px=BODY_SLACK_PX,wrist_slack_px=WRIST_SLACK_PX,
          previous=original,selected=chosen,all_trials=[q for q,_,_ in entries],sources=receipts,
          cameras=inputs['cameras'],body_fits=fits,obj=dict(name=obj.name,sha256=sha(obj)),
          archive=dict(name=archive.name,sha256=sha(archive)),**rendered,exit_status=0))


if __name__ == '__main__':
    main()
