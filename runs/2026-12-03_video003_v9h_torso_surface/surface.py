"""Stabilize local chest and abdomen shape through the late bend."""
from pathlib import Path
import sys

import cv2
import numpy as np

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT/'outputs/video003_v9h_torso_surface'
sys.path.insert(0,str(RUN.parent/'2026-12-03_video003_v9h_bend'))
import bend
from bend import prior, torso, floor, src, read, write, sha, model_rot, rotvec

REFERENCE = (10.5,10.9)
GAIN = .90


def ramp(values, low, high):
    t = np.clip((values-low)/(high-low),0.,1.)
    return t*t*(3.-2.*t)


def restore_track(layer, rows, t, patches):
    poses, roots, headings, betas, _ = prior.load_track(rows)
    parents = layer.parents.numpy()
    rest = (layer.J_regressor@layer.v_template).numpy()
    means = layer.pose_mean.numpy().reshape(-1,3)[25:]
    smooth, rootvec, view, *_ = torso.old.smooth_poses(poses,roots,headings,parents,means,torso.old.time_weights(t))
    bases, origins, axes = prior.floor_tracks(layer,smooth,rootvec,view,betas,patches,floor.floor_frame)
    full = prior.stabilize_torso(smooth,model_rot(rootvec),bases,axes,rest,parents)
    standing, standing_root, target, _ = prior.standing_track(
        layer,full,rootvec,bases,origins,rest,parents,betas,patches)
    weight = ramp(t,*bend.RELEASE)
    standing[:,:21] = rotvec(bend.blend_rotations(model_rot(standing[:,:21]),model_rot(smooth[:,:21]),weight))
    standing[:,23:] = smooth[:,23:]
    roots = bend.blend_rotations(standing_root,bases.swapaxes(-1,-2)@model_rot(rootvec),weight)
    track, roots = prior.post_filter(standing,roots,roots,parents,means,t,.060)
    return track, roots, betas, target, rest, weight


def rigid_alignment(reference, current):
    a = reference-reference.mean(axis=0)
    b = current-current.mean(axis=0)
    u,_,vt = np.linalg.svd(a.T@b)
    u[:,-1] *= np.linalg.det(u@vt)
    rot = u@vt
    return rot,current.mean(axis=0)-reference.mean(axis=0)@rot


def region_weights(layer, rest):
    template = layer.v_template.numpy()
    weights = layer.lbs_weights.numpy()
    trunk = weights[:,[0,3,6,9]].sum(axis=1)
    regions = torso.chest_abdomen(template,rest)
    bands = {}
    for name,joint in [('chest',9),('abdomen',3)]:
        x,y,z = (template-rest[joint]).T
        horizontal = 1-ramp(abs(x),.11,.18)
        vertical = 1-ramp(abs(y),.065,.118)
        anterior = ramp(z,.022,.055)
        band = horizontal*vertical*anterior*ramp(trunk,.45,.88)
        band[regions[name]] = 1.
        bands[name] = band
    return regions,bands


def patch_metrics(samples):
    i,j = np.triu_indices(samples.shape[1],k=1)
    distances = np.linalg.norm(samples[:,i]-samples[:,j],axis=-1)
    low,high = np.percentile(distances,[5,95],axis=0)
    return float(1000*np.sqrt(np.mean((high-low)**2)))


def main():
    torso.old.arm_job.early.torch.set_num_threads(1)
    cv2.setNumThreads(1)
    rows = read(prior.FULL/'all/evidence/frames.json')
    t = np.asarray([r['pts_s'] for r in rows])
    model,_ = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face,np.int32)
    patches = np.asarray(read(floor.PATCHES)['neutral_sole_vertex_patches'])
    poses,roots,betas,target,rest,weight = restore_track(layer,rows,t,patches)
    regions,bands = region_weights(layer,rest)

    # Use a near-typical frame immediately before the bend for the two surface patches.
    reference_ids = np.flatnonzero((t>=REFERENCE[0])&(t<=REFERENCE[1]))
    reference_frame = reference_ids[len(reference_ids)//2]
    def mesh(i):
        return src.mesh(layer,poses[i],dict(global0=rotvec(roots[i]),betas=betas))
    reference,_ = mesh(reference_frame)
    affected = np.flatnonzero(np.sum(list(bands.values()),axis=0)>0.)
    assert np.all(layer.lbs_weights.numpy()[affected][:,[1,2,4,5,7,8,10,11]].sum(axis=1)<.55)
    assert not np.intersect1d(affected,patches).size
    blend = {k:w[affected] for k,w in bands.items()}
    denominator = np.maximum(1.,np.sum(list(blend.values()),axis=0))
    per_region = {k:{'old':[],'new':[]} for k in regions}
    floor.SCALE = 225
    archive = ROOT/'outputs/video003_v9h_bend'
    paths = []
    correction_peak = 0.
    old_joints, revised_joints = [], []
    checked = []
    for i,row in enumerate(rows):
        name = row['pair']+'.jpg'
        image = OUT/'frames'/name
        paths.append(image)
        v,j = mesh(i)
        correction = np.zeros((len(affected),3))
        if weight[i]>0.:
            for k,ids in regions.items():
                rot,delta = rigid_alignment(reference[ids],v[ids])
                correction += blend[k][:,None]*(reference[affected]@rot+delta-v[affected])
        correction *= (GAIN*weight[i]/denominator)[:,None]
        revised = v.copy()
        revised[affected] += correction
        correction_peak = max(correction_peak,float(np.max(np.linalg.norm(correction,axis=1))))
        shift = np.zeros(3)
        shift[[0,2]] = target-v[patches].mean(axis=(0,1,2))[[0,2]]
        shift[1] = -v[:,1].min()
        assert abs((revised+shift)[:,1].min())<1e-7
        old_joints.append(j[:22]+shift)
        revised_joints.append(j[:22]+shift)
        for key,ids in regions.items():
            per_region[key]['old'].append(v[ids])
            per_region[key]['new'].append(revised[ids])
        if weight[i]==0.:
            path = archive/'frames'/name
            if i in (0,396,633):
                sample = torso.render_panel(v+shift,faces,patches,'Standing gesture')
                ok,jpg = cv2.imencode('.jpg',sample,[cv2.IMWRITE_JPEG_QUALITY,94])
                assert ok and jpg.tobytes()==path.read_bytes()
                checked.append(i)
            paths[-1] = path
        else:
            sample = torso.render_panel(revised+shift,faces,patches,'Standing gesture')
            assert cv2.imwrite(str(image),sample,[cv2.IMWRITE_JPEG_QUALITY,94])
    within = (t>=bend.RELEASE[0])&(t<=bend.BEND[1])
    stats = {k:{v:patch_metrics(np.stack(arr)[within]) for v,arr in group.items()}
             for k,group in per_region.items()}
    assert all(v['new']<.6*v['old'] for v in stats.values()),stats
    motion = bend.summarize(bend.leg_torso(np.stack(revised_joints)),t)
    assert np.array_equal(old_joints,revised_joints)
    inputs = read(bend.RUN/'evidence/video.json')
    old_motion = read(bend.RUN/'evidence/motion.json')['metrics']['result']
    for key, values in motion.items():
        assert np.allclose(values,old_motion[key],atol=1e-6)
    write(RUN/'evidence/motion.json',dict(frames=len(t),reference_frame=int(reference_frame),reference_s=t[reference_frame],
          corrected_vertices=len(affected),correction_gain=GAIN,correction_start_s=bend.RELEASE[0],
          full_correction_s=bend.RELEASE[1],max_correction_mm=1000*correction_peak,
          patch_variation_mm=stats,measurement_window_s=[bend.RELEASE[0],bend.BEND[1]],
          knee_and_torso=motion,max_joint_delta_mm=0.,early_matching_checks=checked,
          reused_frames=int(np.count_nonzero(weight==0))))
    encoder = torso.module('timeline_encoder',ROOT/'runs/2026-12-02_video003_v8h_temporal/encode.py')
    encoder.OUT = OUT
    # The established encoder requires image paths relative to its output directory.
    prefix = OUT/'original_frames'
    if not prefix.exists():
        prefix.symlink_to(archive/'frames',target_is_directory=True)
    paths = [prefix/p.name if p.parent==archive/'frames' else p for p in paths]
    bins = Path(read(ROOT/'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    source = ROOT/inputs['path']
    assert sha(source)==inputs['sha256']
    probe = encoder.probe(bins,source)
    ticks = np.asarray([f['pts'] for f in probe['frames']])
    assert np.array_equal(ticks,np.rint(t*60000)) and probe['streams'][0]['time_base']=='1/60000'
    result = encoder.encode(bins,'video003_v9h_bend_stable_torso',paths,ticks,probe['streams'][0]['duration_ts'])
    write(RUN/'evidence/video.json',result)
    print(stats,flush=True)


if __name__=='__main__':
    main()
