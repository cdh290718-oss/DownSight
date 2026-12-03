"""Reapply the five-second standing workflow to the archived full v9h track."""
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT/'outputs/video003_v9h_standing_rerender'
FULL = ROOT/'outputs/video003_v9h_full'
ARCHIVE = ROOT/'outputs/video003_v8h_5s'
sys.path.insert(0,str(ROOT/'runs/2026-12-02_video003_standing_gesture'))
import standing
from standing import torso, floor, src, read, write, sha, model_rot, rotvec
from egosmplx_pipeline.golden_d_views import floor_frame as raw_floor_frame


def load_track(rows):
    poses, roots, headings, betas, raw_global = [], [], [], [], []
    for i, row in enumerate(rows):
        folder = (ARCHIVE/f'b{i//20*20:04d}' if i < 290 else FULL/f'b{290+(i-290)//20*20:04d}')
        index = next(r['offset']+2 for r in read(folder/'fit/0/selected.json') if r['pair']==row['pair'])
        path = ROOT/read(FULL/'v9h_logs'/f'{i:04d}.json')['receipt']
        receipt = read(path)
        assert receipt['frame']==row['pair'] and sha(path.with_name('v9h.npy'))==receipt['v9h_sha256']
        pose = np.load(path.with_name('v9h.npy'))
        with np.load(folder/'fit/0/selected.npz') as params:
            root = src.mat(params['global0'][index].reshape(3))
            headings.append(src.mat(params['delta'][index].reshape(3))@root)
            roots.append(src.mat(pose[21])@root)
            betas.append(params['betas'][index])
            raw_global.append(params['global0'][index].reshape(3))
        poses.append(pose)
    assert np.allclose(betas,betas[0])
    return np.stack(poses), np.stack(roots), np.stack(headings), betas[0], np.stack(raw_global)


def floor_tracks(layer, poses, rootvec, headings, betas, patches, fit_floor):
    bases, origins, axes = [], [], []
    for pose, root, heading in zip(poses, rootvec, headings):
        verts,joints = src.mesh(layer,pose,dict(global0=root,betas=betas))
        _,basis,origin = fit_floor([verts],patches,heading)
        bases.append(basis)
        origins.append(origin)
        axes.append(torso.unit((joints[12]-joints[3])@basis))
    return np.stack(bases), np.stack(origins), np.stack(axes)


def stabilize_torso(poses, roots, bases, axes, rest, parents):
    """Use the archived chest/abdomen parameters and wrist compensation."""
    local = model_rot(poses[:,:21])
    new = local.copy()
    for j in torso.SPINE:
        track = Rotation.from_matrix(local[:,j-1])
        ref = track.mean()
        new[:,j-1] = (ref*Rotation.from_rotvec(torso.GAIN*(ref.inv()*track).as_rotvec())).as_matrix()
    target_mean = torso.unit(axes.mean(axis=0))
    for i, (root, basis, axis) in enumerate(zip(roots,bases,axes)):
        prior, prior_xyz = torso.fk(local[i],root,rest,parents)
        current, xyz = torso.fk(new[i],root,rest,parents)
        target = basis@torso.unit((1-torso.LEAN_GAIN)*target_mean+torso.LEAN_GAIN*axis)
        new[i,2] = root.T @ torso.swing(xyz[12]-xyz[3],target) @ current[3]
        current,_ = torso.fk(new[i],root,rest,parents)
        new[i,11] = current[9].T @ prior[12]
        for side in range(2):
            torso.reach(prior,prior_xyz,new[i],root,rest,parents,side)
    result = poses.copy()
    result[:,:21] = rotvec(new)
    return result


def standing_track(layer, poses, rootvec, bases, origins, rest, parents, betas, patches):
    local = model_rot(poses[:,:21])
    display_roots = bases.swapaxes(-1,-2) @ model_rot(rootvec)
    support = np.array(standing.LEGS+standing.SPINE)-1
    ref = standing.typical_frame(np.concatenate([display_roots[:,None],local[:,support]],axis=1))
    roots = standing.near_reference(display_roots,display_roots[ref],standing.FRACTION['root'])
    new = local.copy()
    for ids,name in [(standing.LEGS,'legs'),(standing.SPINE,'spine'),
                     ([12,15],'neck_head'),([13,14],'clavicles')]:
        ix = np.array(ids)-1
        new[:,ix] = standing.near_reference(local[:,ix],local[ref,ix],standing.FRACTION[name])
    verts,_ = src.mesh(layer,poses[ref],dict(global0=rootvec[ref],betas=betas))
    target = ((verts-origins[ref]) @ bases[ref])[patches].mean(axis=(0,1,2))[[0,2]]
    result = poses.copy()
    for i in range(len(poses)):
        prior,_ = torso.fk(local[i],display_roots[i],rest,parents)
        current,_ = torso.fk(new[i],roots[i],rest,parents)
        for j in standing.ARM:
            new[i,j-1] = current[parents[j]].T @ prior[j]
            current[j] = prior[j]
    result[:,:21] = rotvec(new)
    result[:,21:23] = 0
    return result, roots, target, ref


def geometry(layer, poses, roots, betas, patches, target, render=None):
    joints, feet, clearance = [], [], []
    for i,(pose,root) in enumerate(zip(poses,rotvec(roots))):
        verts,j = src.mesh(layer,pose,dict(global0=root,betas=betas))
        shift = np.zeros(3)
        shift[[0,2]] = target-verts[patches].mean(axis=(0,1,2))[[0,2]]
        shift[1] = -verts[:,1].min()
        posed = verts+shift
        joints.append(j[:22]+shift)
        feet.append(posed[patches].mean(axis=(1,2)))
        clearance.append(abs(posed[:,1].min()))
        if render is not None:
            render(i,posed)
    return np.stack(joints), np.stack(feet), max(clearance)


def measurements(joints, feet, palms, t):
    dt = np.diff(t)
    regions = {'left_wrist':joints[:,20], 'right_wrist':joints[:,21],
               'chest':joints[:,12], 'pelvis':joints[:,0]}
    data = {}
    for name,pos in regions.items():
        velocity = np.diff(pos,axis=0)/dt[:,None]
        acceleration = np.diff(velocity,axis=0)/(.5*(dt[:-1]+dt[1:]))[:,None]
        data[name] = dict(
            acceleration_p95_m_s2=float(np.percentile(np.linalg.norm(acceleration,axis=1),95)),
            acceleration_rms_m_s2=float(np.sqrt(np.mean(np.sum(acceleration**2,axis=1)))),
            range_mm=float(np.linalg.norm(standing.ranges(pos))*1000))
    angle = np.linalg.norm(rotvec(palms[1:] @ palms[:-1].swapaxes(-1,-2)),axis=-1)*180/np.pi
    data['palms_speed_p95_deg_s'] = np.percentile(angle/dt[:,None],95,axis=0).tolist()
    data['feet_range_mm'] = (np.linalg.norm(standing.ranges(feet),axis=-1)*1000).tolist()
    return data


def post_filter(poses, roots, headings, parents, means, t, sigma):
    """Smooth the final display-space motion after arm compensation."""
    dt = np.diff(t)
    width = np.r_[dt[0], (dt[:-1]+dt[1:])/2, dt[-1]]
    delta = (t[:,None]-t[None,:])/sigma
    weights = np.exp(-.5*delta**2)*width
    weights[abs(delta)>3] = 0
    weights /= weights.sum(axis=1,keepdims=True)
    filtered, rootvec, *_ = torso.old.smooth_poses(poses,roots,headings,parents,means,weights)
    return filtered, model_rot(rootvec)


def main():
    torso.old.arm_job.early.torch.set_num_threads(1)
    cv2.setNumThreads(1)
    rows = read(FULL/'all/evidence/frames.json')
    t = np.array([r['pts_s'] for r in rows])
    previous = read(FULL/'verification.json')
    assert len(t)==previous['frames'] and np.all(np.diff(t)>0)
    poses, roots, headings, betas, raw_global = load_track(rows)
    model,_ = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face,np.int32)
    parents = layer.parents.numpy()
    rest = (layer.J_regressor@layer.v_template).numpy()
    means = layer.pose_mean.numpy().reshape(-1,3)[25:]
    patches = np.asarray(read(floor.PATCHES)['neutral_sole_vertex_patches'])
    smooth, rootvec, view, *_ = torso.old.smooth_poses(poses,roots,headings,parents,means,torso.old.time_weights(t))

    # Reproduce the prior full-clip presentation for a like-for-like measurement.
    old_bases, old_origins, _ = floor_tracks(layer,poses,raw_global,headings,betas,patches,
                                             lambda mesh, _, heading: raw_floor_frame(mesh,heading))
    old = standing_track(layer,smooth,rootvec,old_bases,old_origins,rest,parents,betas,patches)

    # The short workflow first estimated the floor from the smoothed meshes
    # and headings, then stabilized the torso and compensated the wrists.
    bases, origins, axes = floor_tracks(layer,smooth,rootvec,view,betas,patches,floor.floor_frame)
    stabilized = stabilize_torso(smooth,model_rot(rootvec),bases,axes,rest,parents)
    restored = standing_track(layer,stabilized,rootvec,bases,origins,rest,parents,betas,patches)
    print('Restored three-stage poses',flush=True)
    sigma = .060
    final_poses, final_roots = post_filter(restored[0],restored[1],restored[1],parents,means,t,sigma)
    revised = (final_poses, final_roots, restored[2], restored[3])
    floor.SCALE = 225
    old_body, old_root, old_target, _ = old
    image_delta = {}
    for i in (0, 230, len(t)//2, len(t)-1):
        def compare(_, verts):
            img = torso.render_panel(verts,faces,patches,'Standing gesture')
            ok, jpg = cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,94])
            assert ok
            expected = cv2.imread(str(FULL/'standing_frames'/(rows[i]['pair']+'.jpg')))
            image_delta[rows[i]['pair']] = float(np.mean(cv2.absdiff(cv2.imdecode(jpg,cv2.IMREAD_COLOR),expected)))
        geometry(layer,old_body[i:i+1],old_root[i:i+1],betas,patches,old_target,compare)
    assert max(image_delta.values()) < .2, image_delta
    results = {}
    for name,(body, root, target,ref) in [('previous',old),('restored',restored),('revised',revised)]:
        joints, feet, clearance = geometry(layer,body,root,betas,patches,target)
        palm = np.stack([torso.fk(local,r,rest,parents)[0][20:22]
                         for local,r in zip(model_rot(body[:,:21]),root)])
        results[name] = dict(motion=measurements(joints,feet,palm,t),reference_frame=ref,
                             max_floor_clearance_mm=clearance*1000)
    write(RUN/'evidence/motion.json',dict(frames=len(t),first_sigma_ms=torso.old.SIGMA*1000,
                                         final_sigma_ms=sigma*1000,stages=results,
                                         baseline_reproduced_frame_pixel_mean_abs_bgr=image_delta))
    print({k:v['motion']['left_wrist'] for k,v in results.items()},flush=True)
    for wrist in ('left_wrist','right_wrist'):
        a,b = [results[k]['motion'][wrist] for k in ('previous','revised')]
        assert b['acceleration_p95_m_s2'] < a['acceleration_p95_m_s2']
        assert b['range_mm'] > .90*a['range_mm']

    paths = []
    def render(i, verts):
        path = OUT/'frames'/(rows[i]['pair']+'.jpg')
        image = torso.render_panel(verts,faces,patches,'Standing gesture')
        assert cv2.imwrite(str(path),image,[cv2.IMWRITE_JPEG_QUALITY,94])
        paths.append(path)
    geometry(layer,final_poses,final_roots,betas,patches,restored[2],render)
    encoder = torso.module('full_encoder',ROOT/'runs/2026-12-02_video003_v8h_temporal/encode.py')
    encoder.OUT = OUT
    bins = Path(read(ROOT/'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    baseline = FULL/'video003_v9h_standing.mp4'
    assert sha(baseline)==previous['videos']['standing']['sha256']
    probe = encoder.probe(bins,baseline)
    ticks = np.array([r['pts'] for r in probe['frames']])
    assert np.array_equal(ticks,np.rint(t*60000)) and probe['streams'][0]['time_base']=='1/60000'
    end = probe['streams'][0]['duration_ts']
    result = encoder.encode(bins,'video003_v9h_standing_smoother',paths,ticks,end)
    write(RUN/'evidence/video.json',result)
    print('Verified smoother full clip',flush=True)


if __name__=='__main__':
    main()
