"""Rebuild the selected poses, smooth on SO(3), and reskin before floor rendering."""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
PREVIEW = RUN.parent/'2026-12-02_video003_v8h_5s'
OUT = ROOT/'outputs/video003_v8h_temporal'
SIGMA = .045
sys.path.insert(0, str(PREVIEW))
import job  # Binds the same archived solver imports as the source sequence.
from body_job import module
import body_job
import arm_job
from paths_local import WORK, read, write, sha

floor = module('floor_views',RUN.parent/'2026-12-02_arm_wrist_floor_views/render.py')
src = arm_job.early.src


def model_rot(vec):
    return Rotation.from_rotvec(np.asarray(vec).reshape(-1,3)).as_matrix().reshape((*vec.shape[:-1],3,3))


def rotvec(mats):
    return Rotation.from_matrix(mats.reshape(-1,3,3)).as_rotvec().reshape((*mats.shape[:-2],3))


def reload_poses(layer, rows, patches):
    means = layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral = np.zeros((53,3),np.float32)
    neutral[23:] = -means
    _,rh = src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    rest = (layer.J_regressor @ layer.v_template).numpy().astype(float)
    parents = layer.parents.numpy()
    elbows = [arm_job.forearm.elbow_model.Elbow(rest,j) for j in range(2)]
    published = read(PREVIEW/'evidence/frames.json')
    poses, roots, headings, joints = [],[],[],[]
    maximum_basis_error = 0.
    display_basis = []
    for batch_dir in sorted(WORK.glob('b[0-9]*')):
        body_job.FOLDER = batch_dir/'fit/0'
        src.OUT = batch_dir
        cases,_ = body_job.inputs()
        hands = read(batch_dir/'evidence/hands.json')['samples']
        with np.load(batch_dir/'checkpoints.npz') as saved:
            for idx,(key,case) in enumerate(cases.items()):
                i = len(poses)
                assert key==rows[i]['pair'] and published[i]['left']==i
                pack = case['pack']
                assert not np.any(pack['betas'])
                body = case['body'].copy()
                heading = src.mat(body[21]) @ src.mat(pack['global0'])
                panel = read(batch_dir/'panels'/(key+'.json'))
                choice = panel['choice']
                assert choice==published[i]['chosen']
                if choice is not None:
                    trials = read(batch_dir/(key+'_forearm.json'))
                    trial = trials['trials'][choice]
                    mode,start,step = trial['start'].split('_')
                    group = arm_job.early.MODES.index(mode)*len(arm_job.early.SEEDS)+int(start)
                    body[:23] = saved[step][group*len(cases)+idx]
                    for j,(elbow,side) in enumerate(zip(elbows,('left','right'))):
                        ang = elbow.decompose(src.mat(body[17+j]))
                        twist = trial['target_twist']
                        ang[2] = trials['base']['elbow'][side]['twist_deg'] if twist=='original' else twist
                        body[17+j] = src.rv(elbow.compose(ang))
                rotations = arm_job.prior.fk(body,pack,rest,parents)[1]
                receipts = arm_job.early.gate.receipts_for_attachment(key,hands[key])
                pose = src.attach(body,layer,means,rh,case['views'],receipts,key,rotations)[0]
                vertices,j = src.mesh(layer,pose,pack)
                _,basis,origin = floor.floor_frame([vertices],patches,heading)
                basis_error = np.max(abs(basis-np.array(panel['basis'])))
                assert basis_error < 1e-7 and np.max(abs(origin-np.array(panel['origin']))) < 1e-7
                maximum_basis_error = max(maximum_basis_error,basis_error)
                poses.append(pose)
                roots.append(src.mat(pose[21]) @ src.mat(pack['global0']))
                headings.append(heading)
                joints.append(j)
                display_basis.append(basis)
    assert len(poses)==len(rows)==len(published)
    return np.stack(poses),np.stack(roots),np.stack(headings),np.stack(joints),np.stack(display_basis),maximum_basis_error


def smooth_rotations(values,weights):
    weighted = np.einsum('nt,tjab->njab',weights,values,optimize=True)
    u,_,vt = np.linalg.svd(weighted)
    u[..., :, -1] *= np.linalg.det(u @ vt)[...,None]
    return u @ vt


def time_weights(t):
    delta = t[:,None]-t[None,:]
    # Integrate on the irregular time grid. At the endpoints renormalize over
    # available observations; no padding from the rest of the recording.
    dt = np.diff(t)
    width = np.r_[dt[0],(dt[:-1]+dt[1:])/2,dt[-1]]
    weights = np.exp(-.5*(delta/SIGMA)**2)*width
    weights[abs(delta)>3*SIGMA] = 0
    return weights/weights.sum(axis=1,keepdims=True)


def smooth_poses(poses,roots,headings,parents,hand_mean,weights):
    world = np.empty((len(poses),22,3,3))
    world[:,0] = roots
    local = model_rot(poses[:,:21])
    for j in range(1,22):
        world[:,j] = world[:,parents[j]] @ local[:,j-1]
    filtered = smooth_rotations(world,weights)
    relative = filtered[:,parents[1:22]].swapaxes(-1,-2) @ filtered[:,1:22]
    result = poses.copy()
    result[:,:21] = rotvec(relative)
    result[:,21] = 0  # global0 will hold the full filtered root orientation.
    result[:,22] = weights @ poses[:,22]
    finger = model_rot(poses[:,23:]+hand_mean)
    result[:,23:] = rotvec(smooth_rotations(finger,weights))-hand_mean
    view = smooth_rotations(headings[:,None],weights)[:,0]
    palm_delta = rotvec(filtered[:,20:22] @ world[:,20:22].swapaxes(-1,-2))
    return result,rotvec(filtered[:,0]),view,np.rad2deg(np.linalg.norm(palm_delta,axis=-1)),world[:,20:22]


def trajectories(joints,t):
    paths = {'left_wrist':joints[:,20], 'right_wrist':joints[:,21],
             'chest':joints[:,9], 'left_elbow':joints[:,18], 'right_elbow':joints[:,19]}
    report = {}
    for name,xyz in paths.items():
        rel = xyz-joints[:,0]
        dt = np.diff(t)[:,None]
        vel = np.diff(rel,axis=0)/dt
        accel = np.diff(vel,axis=0)/((dt[:-1]+dt[1:])*.5)
        span = np.percentile(rel,95,axis=0)-np.percentile(rel,5,axis=0)
        report[name] = dict(accel_rms_m_s2=float(np.sqrt(np.mean(np.sum(accel**2,axis=1)))),
                            robust_range_mm=float(1000*np.linalg.norm(span)))
    return report


def main():
    arm_job.early.torch.set_num_threads(1)
    cv2.setNumThreads(1)
    rows = read(WORK/'all/evidence/frames.json')
    original = WORK/'video003_v8h_first5s.mp4'
    assert sha(original)==read(PREVIEW/'evidence/encoded.json')['sha256']
    t = np.array([r['pts_s'] for r in rows])
    assert np.all(np.diff(t)>0)
    model,_ = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face,np.int32)
    patches = np.asarray(read(floor.PATCHES)['neutral_sole_vertex_patches'])
    poses,roots,headings,raw,raw_basis,basis_error = reload_poses(layer,rows,patches)
    print('Verified archived geometry for',len(raw),'frames',flush=True)
    weights = time_weights(t)
    means = layer.pose_mean.numpy().reshape(-1,3)[25:]
    smoothed,global0,view,palm_delta,raw_palms = smooth_poses(poses,roots,headings,layer.parents.numpy(),means,weights)
    floor.SCALE = 247
    filtered,contacts,display_basis = [],[],[]
    for i,row in enumerate(rows):
        vertices,joints = src.mesh(layer,smoothed[i],dict(global0=global0[i],betas=np.zeros(10)))
        (v,),basis,_ = floor.floor_frame([vertices],patches,view[i])
        display_basis.append(basis)
        contacts.append(float(v[:,1].min()*1000))
        filtered.append(joints)
        panels = []
        for label,coords in [('Front',v),('Side',v @ floor.SIDE)]:
            im = floor.panel(coords,faces,patches)
            bar = np.full((34,floor.W,3),42,np.uint8)
            cv2.putText(bar,label,(15,23),cv2.FONT_HERSHEY_SIMPLEX,.55,(246,246,246),1,cv2.LINE_AA)
            panels.append(np.vstack((bar,im)))
        floor.save(OUT/'frames'/(row['pair']+'.jpg'),np.hstack(panels))
    contacts = np.asarray(contacts)
    assert np.max(abs(contacts)) < 1e-8
    filtered = np.stack(filtered)
    np.savez_compressed(OUT/'smoothed_pose.npz',pose=smoothed,global0=global0,pts=t,betas=np.zeros(10))
    peak,side = np.unravel_index(np.argmax(palm_delta),palm_delta.shape)
    neighbors = {}
    for j in [peak-1,peak+1]:
        if 0<=j<len(t):
            angle = rotvec(raw_palms[peak,side] @ raw_palms[j,side].T)
            neighbors[rows[j]['pair']] = float(np.rad2deg(np.linalg.norm(angle)))
    write(RUN/'evidence/motion.json',dict(n=len(t),sigma_s=SIGMA,window_radius_s=3*SIGMA,
          max_source_basis_error=basis_error,source_sha256=sha(original),pose_sha256=sha(OUT/'smoothed_pose.npz'),
          before=trajectories(raw,t),after=trajectories(filtered,t),max_abs_floor_mm=float(np.max(abs(contacts))),
          display_before=trajectories(raw @ raw_basis,t),
          display_after=trajectories(filtered @ np.stack(display_basis),t),
          peak_palm=dict(frame=rows[peak]['pair'],time_s=t[peak],side=['left','right'][side],
                         raw_angle_to_neighbors_deg=neighbors),
          palm_change_median_deg=float(np.median(palm_delta)),palm_change_p95_deg=float(np.percentile(palm_delta,95)),
          palm_change_max_deg=float(palm_delta.max()),exit_status=0))
    print('Rendered',len(t),'smoothed poses',flush=True)


if __name__=='__main__':
    main()
