"""Release the standing constraint across the observed late bend."""
from pathlib import Path
import argparse
import sys

import cv2
import numpy as np

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT/'outputs/video003_v9h_bend'
sys.path.insert(0,str(RUN.parent/'2026-12-03_video003_v9h_standing_rerender'))
import rerender as prior
from rerender import torso, floor, src, read, write, sha, model_rot, rotvec

RELEASE = (11.10, 11.90)
REFERENCE = (10.5, 11.0)
BEND = (12.5, 13.65)


def blend_rotations(first, second, amount):
    change = rotvec(first.swapaxes(-1,-2)@second)
    weight = amount.reshape((len(amount),)+(1,)*(change.ndim-1))
    return first@model_rot(change*weight)


def leg_torso(joints):
    hip = joints[:,[1,2]]
    knee = joints[:,[4,5]]
    heel = joints[:,[7,8]]
    thigh = hip-knee
    shin = heel-knee
    cos = np.sum(thigh*shin,axis=-1)/(np.linalg.norm(thigh,axis=-1)*np.linalg.norm(shin,axis=-1))
    flexion = np.rad2deg(np.arccos(np.clip(-cos,-1,1)))
    trunk = joints[:,12]-joints[:,0]
    tilt = np.rad2deg(np.arctan2(trunk[:,2],trunk[:,1]))
    return np.column_stack((flexion,tilt))


def summarize(angles, t):
    def window(bounds):
        return angles[(t>=bounds[0]) & (t<=bounds[1])]
    pre = np.median(window(REFERENCE),axis=0)
    end = np.median(window(BEND),axis=0)
    return dict(pre_deg=pre.tolist(),bend_deg=end.tolist(),change_deg=(end-pre).tolist())


def main(reuse_frames=False):
    torso.old.arm_job.early.torch.set_num_threads(1)
    cv2.setNumThreads(1)
    rows = read(prior.FULL/'all/evidence/frames.json')
    t = np.array([r['pts_s'] for r in rows])
    poses, roots, headings, betas, raw_global = prior.load_track(rows)
    model,_ = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face,np.int32)
    parents = layer.parents.numpy()
    rest = (layer.J_regressor@layer.v_template).numpy()
    means = layer.pose_mean.numpy().reshape(-1,3)[25:]
    patches = np.asarray(read(floor.PATCHES)['neutral_sole_vertex_patches'])
    smooth, rootvec, view, *_ = torso.old.smooth_poses(poses,roots,headings,parents,means,torso.old.time_weights(t))
    bases, origins, axes = prior.floor_tracks(layer,smooth,rootvec,view,betas,patches,floor.floor_frame)
    full = prior.stabilize_torso(smooth,model_rot(rootvec),bases,axes,rest,parents)
    standing_pose, standing_root, target, ref = prior.standing_track(
        layer,full,rootvec,bases,origins,rest,parents,betas,patches)
    old_pose, old_root = prior.post_filter(standing_pose,standing_root,standing_root,parents,means,t,.060)
    shared_pose = smooth.copy()
    shared_pose[:,21:23] = 0
    shared_root = bases.swapaxes(-1,-2)@model_rot(rootvec)
    x = np.clip((t-RELEASE[0])/(RELEASE[1]-RELEASE[0]),0,1)
    w = x*x*(3-2*x)
    joined = standing_pose.copy()
    joined[:,:21] = rotvec(blend_rotations(model_rot(standing_pose[:,:21]),model_rot(shared_pose[:,:21]),w))
    joined[:,23:] = shared_pose[:,23:]
    orientation = blend_rotations(standing_root,shared_root,w)
    final_pose, final_root = prior.post_filter(joined,orientation,orientation,parents,means,t,.060)
    before_release = t < RELEASE[0]-.18
    assert np.allclose(final_pose[before_release],old_pose[before_release],atol=1e-6)
    assert np.allclose(final_root[before_release],old_root[before_release],atol=1e-7)

    metrics = {}
    for name,seq,root in [('standing',old_pose,old_root),('smooth',shared_pose,shared_root)]:
        joints,_,_ = prior.geometry(layer,seq,root,betas,patches,target)
        metrics[name] = summarize(leg_torso(joints),t)
    # Measure raw v9h using precisely the original per-frame display transform.
    raw_joints = []
    for pose,r,heading in zip(poses,raw_global,headings):
        v,j = src.mesh(layer,pose,dict(global0=r,betas=betas))
        _,basis,origin = prior.raw_floor_frame([v],heading)
        raw_joints.append((j[:22]-origin)@basis)
    metrics['raw'] = summarize(leg_torso(np.stack(raw_joints)),t)
    floor.SCALE = 225
    paths = []
    def render(i, verts):
        path = OUT/'frames'/(rows[i]['pair']+'.jpg')
        paths.append(path)
        if reuse_frames and i not in (0,len(rows)//2,len(rows)-1):
            assert path.is_file()
            return
        image = torso.render_panel(verts,faces,patches,'Standing gesture')
        if reuse_frames:
            ok,encoded = cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,94])
            assert ok and encoded.tobytes()==path.read_bytes()
        else:
            assert cv2.imwrite(str(path),image,[cv2.IMWRITE_JPEG_QUALITY,94])
    joints,_,clearance = prior.geometry(layer,final_pose,final_root,betas,patches,target,render)
    metrics['result'] = summarize(leg_torso(joints),t)
    # The standing start and original start have different initial flexion.
    # Check the bend endpoint directly and require later flexion to increase.
    bend_delta = np.abs(np.array(metrics['result']['bend_deg'])-metrics['smooth']['bend_deg'])
    write(RUN/'evidence/motion.json',dict(angles=['left_knee_flexion','right_knee_flexion','torso_pitch'],
          metrics=metrics,reference_window_s=REFERENCE,bend_window_s=BEND,release_s=RELEASE,
          max_floor_clearance_mm=clearance*1000,reference_frame=ref,
          result_endpoint_delta_from_smooth_deg=bend_delta.tolist(),
          early_verified_frames=int(before_release.sum()),frames=len(t)))
    assert np.max(bend_delta)<2., bend_delta
    assert np.all(np.array(metrics['result']['change_deg'][:2])>20.)
    encoder = torso.module('timeline_encoder',ROOT/'runs/2026-12-02_video003_v8h_temporal/encode.py')
    encoder.OUT = OUT
    bins = Path(read(ROOT/'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    v = read(prior.RUN/'evidence/video.json')
    baseline = ROOT/v['path']
    assert sha(baseline)==v['sha256']
    archive = encoder.probe(bins,baseline)
    ticks = np.array([f['pts'] for f in archive['frames']])
    assert archive['streams'][0]['time_base']=='1/60000' and np.array_equal(ticks,np.rint(t*60000))
    end = archive['streams'][0]['duration_ts']
    write(RUN/'evidence/video.json',encoder.encode(bins,'video003_v9h_bend_preserved',paths,ticks,end))
    print('Verified complete motion-preserving clip',flush=True)

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reuse-frames', action='store_true', help='Reuse already rendered JPEGs from the same settings')
    main(parser.parse_args().reuse_frames)
