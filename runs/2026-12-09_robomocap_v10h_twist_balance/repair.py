"""Redistribute forearm twist after temporal smoothing while retaining palm targets."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import argparse
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from egosmplx_pipeline.io import read, sha, write

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
sys.path.insert(0,str(ROOT/'runs/2026-12-09_robomocap_silhouette_diagnosis'))
from audit_robo import ARCHIVE, WORK, close_to_floor, floor, presentation_track, ref, src, torso, wrist_width
from detail import draw_in_view, wrist_panel

GEOMETRY = ROOT/'runs/2026-11-29_video004_wrist_geometry/audit.py'
spec = spec_from_file_location('twist_material_sections',GEOMETRY)
loops = module_from_spec(spec)
spec.loader.exec_module(loops)
sys.path.insert(0,str(ROOT/'runss/2026-12-02_golden_d_v9h'))
from collision_cpu import intersections

OUT = ROOT/'outputs/robomocap_v10h_twist_balance_20261209/continuous'
COARSE = np.arange(-100.,101.,5.)
MAX_STEP_DEG = 30.
ZERO = int(np.flatnonzero(COARSE==0)[0])
ELBOW_OFFSETS = (-20,0,20)
WRIST_OFFSETS = (-20,-10,0)
SIDES = ('left','right')


def materials(vertices, rings):
    diameter = []
    for cut in rings:
        points = loops.contour(vertices,cut)
        q = points-points.mean(axis=0)
        area = .5*np.linalg.norm(np.cross(q,np.roll(q,-1,axis=0)).sum(axis=0))
        diameter.append(2000*np.sqrt(area/np.pi))
    return np.asarray(diameter)


def transfer(pose, side, axis, amount):
    if amount == 0.:
        return pose
    correction = Rotation.from_rotvec(np.deg2rad(amount)*axis)
    result = pose.copy()
    e,w = 17+side,19+side
    result[e] = (Rotation.from_rotvec(pose[e])*correction).as_rotvec()
    result[w] = (correction.inv()*Rotation.from_rotvec(pose[w])).as_rotvec()
    return result


def widths(v, j, forearms, elbow_rings, wrist_rings):
    elbow = np.stack([materials(v,r) for r in elbow_rings])
    wrist = np.stack([materials(v,r) for r in wrist_rings])
    return np.column_stack((wrist_width(v,j,forearms),elbow,wrist))


def crossing_counts(vertices, faces, arms):
    pairs = np.asarray(intersections(vertices,faces)).reshape(-1,2)
    touched = arms[pairs]
    union = touched.any(axis=(1,2))
    return np.r_[len(pairs),touched.any(axis=1).sum(axis=0),union.sum()]


def smooth_choice(cost, t):
    """Find a low-cost twist trajectory with a penalty for rapid roll changes."""
    count,states = cost.shape
    trace = np.full((count,states),-1,dtype=int)
    optimum = cost[0].copy()
    steps = COARSE[:,None]-COARSE[None,:]
    for i in range(1,count):
        momentum = .035*(steps/25.)**2 * ((1/30)/(t[i]-t[i-1]))
        momentum[np.abs(steps)>MAX_STEP_DEG] = np.inf
        prev = optimum[:,None]+momentum
        trace[i] = prev.argmin(axis=0)
        optimum = cost[i]+prev.min(axis=0)
    path = np.empty(count,dtype=int)
    path[-1] = np.argmin(optimum)
    for i in range(count-1,0,-1):
        path[i-1] = trace[i,path[i]]
    return path


def choose_track(pose, roots, times, layer, beta, faces, axes, forearms, elbow_rings, wrist_rings, arms):
    n = len(pose)
    packs = [dict(global0=v,betas=beta) for v in ref.rotvec(roots)]
    base = [src.mesh(layer,p,packs[i]) for i,p in enumerate(pose)]
    base_mesh = [v for v,_ in base]
    base_joints = [j for _,j in base]
    before = np.asarray([widths(v,j,forearms,elbow_rings,wrist_rings) for v,j in base])
    baseline_collision = np.stack([crossing_counts(v,faces,arms) for v in base_mesh])
    costs = np.full((n,2,len(COARSE)),np.inf)
    references = []
    for i,p in enumerate(pose):
        control = p.copy()
        control[19:21] = 0.
        v,j = src.mesh(layer,control,packs[i])
        wrist_reference = np.asarray(wrist_width(v,j,forearms))
        control[17:19] = 0.
        v,_ = src.mesh(layer,control,packs[i])
        elbow_ref = np.stack([materials(v,r) for r in elbow_rings])
        wrist_ref = np.stack([materials(v,r) for r in wrist_rings])
        reference = np.column_stack((wrist_reference,elbow_ref,wrist_ref))
        references.append(reference)
        for side,axis in enumerate(axes):
            base_row = before[i,side]
            shape = reference[side]
            protect_elbow = np.minimum(base_row[1:4],.91*shape[1:4])-.25
            protect_wrist = np.minimum(base_row[4:],.80*shape[4:])-.5
            for c,amount in enumerate(COARSE):
                if c==ZERO:
                    value = base_row
                else:
                    candidate = transfer(p,side,axis,amount)
                    vv,jj = src.mesh(layer,candidate,packs[i])
                    subject = widths(vv,jj,forearms,elbow_rings,wrist_rings)
                    value = subject[side]
                    if (value[0] < base_row[0]-.3 or np.any(value[1:4]<protect_elbow)
                            or np.any(value[4:]<protect_wrist)):
                        continue
                ratio = value/shape
                wrist = 1.2*min(ratio[0],.9) + .36*np.minimum(ratio[4:],.95).mean()
                elbow = .23*np.minimum(ratio[1:4],1.).mean()
                costs[i,side,c] = -(wrist+elbow)+.07*(amount/80.)**2
        if (i+1)%15==0:
            print('Screened',i+1,'frames for elbow and wrist contours',flush=True)

    trial_cache = {}
    single_cache = {}
    for attempt in range(n*2*(len(COARSE)-1)+1):
        path = np.column_stack([smooth_choice(costs[:,side],times) for side in range(2)])
        offending = []
        for i,(left,right) in enumerate(path):
            key = i,int(left),int(right)
            if key in trial_cache:
                if not trial_cache[key]:
                    offending.append(key)
                continue
            if left==right==ZERO:
                trial_cache[key] = True
                continue
            q = transfer(transfer(pose[i],0,axes[0],COARSE[left]),1,axes[1],COARSE[right])
            v,j = src.mesh(layer,q,packs[i])
            counts = crossing_counts(v,faces,arms)
            value = widths(v,j,forearms,elbow_rings,wrist_rings)
            b,shape = before[i],references[i]
            valid = (np.all(counts<=baseline_collision[i]) and np.all(value[:,0]>=b[:,0]-.3)
                     and np.all(value[:,1:4]>=np.minimum(b[:,1:4],.91*shape[:,1:4])-.25)
                     and np.all(value[:,4:]>=np.minimum(b[:,4:],.80*shape[:,4:])-.5))
            trial_cache[key] = bool(valid)
            if not valid:
                offending.append(key)
        if not offending:
            break
        for i,left,right in offending:
            choices = [c for c in ((0,left),(1,right)) if c[1]!=ZERO]
            # Eliminate the arm that gains less on this frame, unless it passes alone.
            options = []
            for side,c in choices:
                if len(choices)==1:
                    options.append((0,side,c))
                    continue
                single = (i,side,c)
                if single not in single_cache:
                    pose1 = transfer(pose[i],side,axes[side],COARSE[c])
                    v,_ = src.mesh(layer,pose1,packs[i])
                    single_cache[single] = np.all(crossing_counts(v,faces,arms)<=baseline_collision[i])
                passes = single_cache[single]
                gain = costs[i,side,ZERO]-costs[i,side,c]
                options.append((int(passes),gain,side,c))
            *_,side,c = min(options)
            costs[i,side,c] = np.inf
        print('Checked collision constraints, round',attempt+1, 'invalid frames',len(offending),flush=True)
    else:
        raise RuntimeError('No compatible trajectory after checking collision constraints')
    corrected = np.stack([p if l==r==ZERO else transfer(transfer(p,0,axes[0],COARSE[l]),1,axes[1],COARSE[r])
                          for p,(l,r) in zip(pose,path)])
    return corrected,COARSE[path],packs,base,before,np.asarray(references),baseline_collision,len(trial_cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    floor.SCALE = 225
    rows = read(WORK/'comparison.json')['rows']
    source = read(ARCHIVE/'chest_evidence.json')
    original = ROOT/source['video']['path']
    assert sha(original) == source['video']['sha256']
    track = WORK/'smoothing_20261209/verified_poses.npz'
    assert sha(track) == source['verified_source_pose_sha256']
    with np.load(track,allow_pickle=False) as data:
        poses,base,beta,timestamps,frames,heading,hashes = [data[k] for k in
            ('pose','global0','betas','times','frames','heading_delta','pose_sha256')]
    assert frames.tolist() == source['frames'] == [r['frame'] for r in rows]
    assert hashes.tolist() == [sha256(p.tobytes()).hexdigest() for p in poses] == [r['pose_sha256'] for r in rows]
    assert len(frames)==90 and not np.any(beta)
    ticks = np.rint((timestamps-timestamps[0])*60000).astype(np.int64)
    assert ticks.tolist() == source['timing_ticks']
    t=ticks/60000
    root = ref.model_rot(poses[:,21])@ref.model_rot(base)
    headings = ref.model_rot(heading)@ref.model_rot(base)
    model,_ = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face,np.int32)
    template = layer.v_template.numpy()
    rest = (layer.J_regressor@layer.v_template).numpy()
    parents = layer.parents.numpy()
    weights = layer.lbs_weights.numpy()
    patches = np.asarray(read(floor.PATCHES)['neutral_sole_vertex_patches'])
    stages = presentation_track(layer,poses,root,headings,beta[0],t,patches,rest,parents)
    final,roots,target,_,_,representative = stages[5:]
    assert int(frames[representative]) == source['standing_reference_frame']
    axes = [torso.unit(rest[20+i]-rest[18+i]) for i in range(2)]
    elbow = [[loops.section(template,faces,rest[18+i],axis,mm) for mm in ELBOW_OFFSETS] for i,axis in enumerate(axes)]
    wrist = [[loops.section(template,faces,rest[20+i],axis,mm) for mm in WRIST_OFFSETS] for i,axis in enumerate(axes)]
    forearms = [faces[weights[faces][:,:,[18+i,20+i]].sum(axis=2).mean(axis=1)>=.65] for i in range(2)]
    arm_ids = [[16+i,18+i,20+i,*range(25+15*i,40+15*i)] for i in range(2)]
    arms = np.column_stack([weights[faces][:,:,ids].sum(axis=2).mean(axis=1)>.25 for ids in arm_ids])
    result,offset,packs,before,measured,reference,base_collisions,checked = choose_track(
        final,roots,t,layer,beta[0],faces,axes,forearms,elbow,wrist,arms)

    out,compare = output/'repaired',output/'compare'
    out.mkdir(exist_ok=True)
    compare.mkdir(exist_ok=True)
    end = source['video']['stream']['duration_ts']
    images = {'repaired':[],'comparison':[]}
    values = []
    palms_max,joints_max = 0.,0.
    i0 = int(np.argmin((measured[:,:,0]/reference[:,:,0]).min(axis=1)))
    preview = {}
    for i,frame in enumerate(frames):
        key=f'robo{frame:04d}'
        v0,j0 = before[i]
        v1,j1 = src.mesh(layer,result[i],packs[i])
        counts = crossing_counts(v1,faces,arms)
        assert np.all(counts<=base_collisions[i])
        d = float(np.max(np.linalg.norm(j1[:22]-j0[:22],axis=1))*1000)
        joints_max=max(d,joints_max)
        original_r=torso.fk(ref.model_rot(final[i,:21]),roots[i],rest,parents)[0]
        repaired_r=torso.fk(ref.model_rot(result[i,:21]),roots[i],rest,parents)[0]
        pal=float(np.rad2deg(Rotation.from_matrix(original_r[20:22]@repaired_r[20:22].transpose(0,2,1)).magnitude()).max())
        palms_max=max(pal,palms_max)
        assert np.array_equal(final[i,23:],result[i,23:])
        old = close_to_floor(v0,patches,target)
        # Use the original floor and camera shift for both versions.
        shown = v1+(old[0]-v0[0])
        old_panel=torso.render_panel(old,faces,patches,'Standing gesture')
        valid,img=cv2.imencode('.jpg',old_panel,[cv2.IMWRITE_JPEG_QUALITY,94])
        assert valid and img.tobytes()==(ARCHIVE/'frames'/f'{key}.jpg').read_bytes()
        fixed=torso.render_panel(shown,faces,patches,'Balanced forearm twist')
        position=out/f'{key}.jpg'
        assert cv2.imwrite(str(position),fixed,[cv2.IMWRITE_JPEG_QUALITY,94])
        images['repaired'].append(position)
        match=np.hstack([old_panel,fixed])
        where=compare/f'{key}.jpg'
        assert cv2.imwrite(str(where),match,[cv2.IMWRITE_JPEG_QUALITY,94])
        images['comparison'].append(where)
        now = widths(v1,j1,forearms,elbow,wrist)
        values.append(dict(frame=int(frame),seconds=float(t[i]),forearm_transfer_deg=offset[i].tolist(),
                           before=measured[i].tolist(),after=now.tolist(),reference=reference[i].tolist(),
                           collisions_before=base_collisions[i].tolist(),collisions_after=counts.tolist()))
        if i==i0:
            side=int(np.argmin(measured[i,:,0]/reference[i,:,0]))
            hand_faces=faces[arms[:,side]]
            p0,basis=wrist_panel(v0,hand_faces,j0,side,f'Before  {measured[i,side,0]:.1f} mm')
            p1=draw_in_view(v1,hand_faces,j1[20+side],basis,f'Balanced  {now[side,0]:.1f} mm')
            sample=output/'wrist_comparison.jpg'
            assert cv2.imwrite(str(sample),np.hstack([p0,p1]))
            preview=dict(frame=int(frame),seconds=float(t[i]),side=SIDES[side],
                         before_mm=float(measured[i,side,0]),after_mm=float(now[side,0]),
                         screenshot=str(sample.relative_to(ROOT)),sha256=sha(sample))
    assert joints_max<.003 and palms_max<.001
    ff=Path(read(ROOT/'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    encoder=torso.module('twist_comp_encoder',ROOT/'runs/2026-12-02_video003_v8h_temporal/encode.py')
    encoder.OUT=output
    videos={key:encoder.encode(ff,'robomocap_v10h_twist_'+key,files,ticks,end) for key,files in images.items()}
    after=np.asarray([v['after'] for v in values])
    reference_before=measured[:,:,0]/reference[:,:,0]
    reference_after=after[:,:,0]/reference[:,:,0]
    np.savez_compressed(output/'repaired_track.npz',pose=result,global0=ref.rotvec(roots),betas=beta[0],
                        times=t,frame=frames,forearm_transfer_deg=offset)
    transfer_steps = np.max(abs(np.diff(offset,axis=0)),axis=0)
    assert np.all(transfer_steps<=MAX_STEP_DEG)
    summary=dict(frame_count=len(frames),seconds=end/60000,original_video_sha256=sha(original),
         same_original_jpeg_count=len(frames),joint_shift_max_mm=joints_max,palm_direction_max_error_deg=palms_max,
         full_mesh_and_arm_intersection_counts_nonincreasing=True,paired_candidates_checked=checked,
         adjusted_frames=int(np.any(offset!=0,axis=1).sum()),
         adjusted_arm_frames=(offset!=0).sum(axis=0).tolist(),
         p05_wrist_width_mm=dict(before=np.percentile(measured[:,:,0],5,axis=0).tolist(),
                                 after=np.percentile(after[:,:,0],5,axis=0).tolist()),
         wrist_thin_frames=dict(before=int(np.any(reference_before<.75,axis=1).sum()),
                                after=int(np.any(reference_after<.75,axis=1).sum())),
         elbow_center_p05_mm=dict(before=np.percentile(measured[:,:,2],5,axis=0).tolist(),
                                  after=np.percentile(after[:,:,2],5,axis=0).tolist()),
         max_frame_to_frame_transfer_delta_deg=transfer_steps.tolist(),
         max_allowed_transfer_step_deg=MAX_STEP_DEG,
         candidate_grid_deg=COARSE.tolist(),
         elbow_offsets_mm=list(ELBOW_OFFSETS),wrist_offsets_mm=list(WRIST_OFFSETS),
         preview=preview,videos=videos,exit_status=0)
    write(output/'verification.json',summary)
    write(output/'frames.json',values)
    print('Verified body and palm targets, geometry and synchronized videos.',flush=True)


if __name__ == '__main__':
    main()
