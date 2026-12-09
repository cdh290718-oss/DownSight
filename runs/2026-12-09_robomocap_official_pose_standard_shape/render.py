"""Render the official RoboMoCap motion on standard neutral SMPL-X."""
from pathlib import Path
import sys

import cv2
import numpy as np
import smplx
import torch

from egosmplx_pipeline.io import read, sha, write

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'runs/2026-12-09_robomocap_silhouette_diagnosis'))
from audit_robo import ARCHIVE, WORK, floor, knee, max_span, official_reference, torso

OUT = ROOT/'outputs/robomocap_official_pose_standard_shape_20261209'


def standard_motion(session, rows, frame_ids):
    actor, _, _, _, official_j, root, _, _, verification = official_reference(rows,frame_ids)
    path = session/'motions/smplx.npz'
    indices = [item['reference_index'] for item in rows]
    with np.load(path,allow_pickle=False) as data:
        pose = {key:data[key][indices].reshape(len(rows),-1)
                for key in ('global_orient','body_pose','left_hand_pose','right_hand_pose')}
        pelvis = data['pelvis'][indices]
        assert np.array_equal(pose['global_orient'],root)
    weight_dir = ROOT.parent/'EgoSMPLX/common/utils/human_model_files/smplx'
    path = weight_dir/'SMPLX_NEUTRAL.npz'
    model = smplx.SMPLX(str(path),gender='neutral',num_betas=10,
                        flat_hand_mean=True,use_pca=False).eval()
    faces = np.asarray(model.faces,np.int32)
    assert np.array_equal(faces,actor.faces)
    resting_pelvis = (model.J_regressor@model.v_template)[0].numpy()
    pose.update(transl=pelvis-resting_pelvis)
    for key,size in (('betas',10),('jaw_pose',3),('leye_pose',3),('reye_pose',3),('expression',10)):
        pose[key] = np.zeros((len(rows),size),np.float32)
    with torch.no_grad():
        result = model(**{key:torch.as_tensor(value,dtype=torch.float32) for key,value in pose.items()})
    vertices = result.vertices.numpy()
    joints = result.joints.numpy()
    error = np.max(np.linalg.norm(joints[:,0]-pelvis,axis=1))
    assert error < 1e-6
    return vertices,joints,faces,pose,official_j,dict(verification,neutral_sha256=sha(path),
                                         source_pelvis_max_error_mm=float(error*1000))


def fixed_view(world, root):
    up = np.array([0.,0.,1.])
    axes = torso.model_rot(root)
    assert np.median(axes[:,:,1]@up) > .8
    horizontal = axes[:,:,0].mean(axis=0)
    right = torso.unit(horizontal-up*(horizontal@up))
    forward = np.cross(right,up)
    assert np.mean(axes[:,:,2]@forward) > .9
    basis = np.stack([right,up,forward],axis=1)
    view = world@basis
    origin = (view.min(axis=(0,1))+view.max(axis=(0,1)))*.5
    origin[1] = view[...,1].min()
    return view-origin,basis,origin


def render():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    floor.SCALE = 225
    source = read(WORK/'comparison.json')
    rows = source['rows']
    archive = read(ARCHIVE/'chest_evidence.json')
    frames = [p['frame'] for p in rows]
    assert len(frames) == 90 and frames == archive['frames']
    times = np.asarray([r['timestamp_s'] for r in rows])
    ticks = np.rint((times-times[0])*60000).astype(np.int64)
    assert ticks.tolist() == archive['timing_ticks']
    end = archive['video']['stream']['duration_ts']
    original = ROOT/archive['video']['path']
    assert sha(original) == archive['video']['sha256']
    window = read(WORK/'window.json')
    pairs = [r['pair'] for r in window['pairs']]
    assert [r['left_frame'] for r in window['pairs']] == frames
    session = WORK/window['session']
    metadata = session/'meta.json'
    assert 'Z-up metres' in read(metadata)['smplx']['frame']

    world,joints,faces,pose,official_j,evidence = standard_motion(session,rows,frames)
    view,basis,origin = fixed_view(world,pose['global_orient'])
    transforms = joints@basis-origin
    assert np.max(abs((view+origin)@basis.T-world)) < 1e-9
    step = np.diff(joints[:,0].astype(np.float64),axis=0)
    delta_error = np.max(abs(np.linalg.norm(step,axis=1)-np.linalg.norm(np.diff(transforms[:,0],axis=0),axis=1)))
    assert delta_error < 1e-9
    patches = np.asarray(read(floor.PATCHES)['neutral_sole_vertex_patches'])
    # Use one viewport for both views and all frames. The standard scale is used
    # unless the actual motion would otherwise leave the fixed viewport.
    original_scale = floor.SCALE
    for view_basis in (np.eye(3),floor.SIDE):
        xy = floor.project((view@view_basis).reshape(-1,3))
        center = np.asarray([floor.CX,floor.CY])
        margin = np.asarray([floor.W,floor.H])-8-center
        spans = xy-center
        factor = min(np.min(margin/np.maximum(spans.max(axis=0),1)), np.min((center-8)/np.maximum(-spans.min(axis=0),1)))
        floor.SCALE *= min(factor,1.)
    assert floor.SCALE > 0

    clip = OUT/'official_frames'
    compare = OUT/'side_comparison'
    for directory in (clip,compare):
        directory.mkdir(exist_ok=True)
    official_paths, compare_paths, stills = [], [], []
    reference_knees = np.asarray([knee(j) for j in official_j])
    standard_knees = np.asarray([knee(j) for j in joints])
    assert np.allclose(reference_knees,[list(r['knee_ref_deg'].values()) for r in rows],atol=.005)
    previous_worst = max(range(len(rows)),key=lambda i:abs(rows[i]['knee_pred_deg']['R']-rows[i]['knee_ref_deg']['R']))
    for i,key in enumerate(pairs):
        image = torso.render_panel(view[i],faces,patches,'Official pose - zero beta')
        official = clip/f'{key}.jpg'
        assert cv2.imwrite(str(official),image,[cv2.IMWRITE_JPEG_QUALITY,94])
        official_paths.append(official)
        previous = cv2.imread(str(ARCHIVE/'frames'/f'{key}.jpg'))
        assert previous.shape == image.shape
        side = previous[:,floor.W:].copy()
        side[:34] = 42
        cv2.putText(side,'Earlier v10h standing / Side',(15,23),cv2.FONT_HERSHEY_SIMPLEX,.55,(246,)*3,1,cv2.LINE_AA)
        match = np.hstack([side,image[:,floor.W:]])
        path = compare/f'{key}.jpg'
        assert cv2.imwrite(str(path),match,[cv2.IMWRITE_JPEG_QUALITY,94])
        compare_paths.append(path)
        if i == previous_worst:
            still = OUT/f'{key}_side_comparison.jpg'
            assert cv2.imwrite(str(still),match,[cv2.IMWRITE_JPEG_QUALITY,94])
            stills.append(str(still.relative_to(ROOT)))

    encoder = torso.module('official_pose_encoder',ROOT/'runs/2026-12-02_video003_v8h_temporal/encode.py')
    encoder.OUT = OUT
    bins = Path(read(ROOT/'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    videos = {}
    for key,files in (('official_pose_zero_beta',official_paths),('official_pose_side_comparison',compare_paths)):
        name = 'robomocap_'+key
        videos[key] = encoder.encode(bins,name,files,ticks,end)
        stream = videos[key]['stream']
        assert (stream['width'],stream['height']) == (860,582)

    heights = view[:,patches,1].mean(axis=(2,3))
    write(OUT/'verification.json',dict(
        frames=frames,seconds=end/60000,timing_ticks=ticks.tolist(),source_reference_indices=[r['reference_index'] for r in rows],
        beta=[0.]*10,standard_template='SMPLX_NEUTRAL', source_meta_sha256=sha(metadata),
        input_earlier_video_sha256=archive['video']['sha256'],source=evidence,
        floor=dict(world_up='Z',basis=basis.tolist(),origin_in_view_m=origin.tolist(),
                   invariant_transform=True,min_mesh_clearance_mm=float(view[...,1].min()*1000),
                   foot_patch_height_mm=(heights*1000).tolist(),
                   original_scale_px_per_m=original_scale,scale_px_per_m=floor.SCALE),
        motion=dict(source_bone_rotations_and_root_orientation_used_directly=True,
                    root_motion_invariance_error_mm=float(delta_error*1000),
                    pelvis_travel_up_and_horizontal_mm=(np.ptp(transforms[:,0],axis=0)*1000).tolist(),
                    standard_knee_angle_span_deg=max_span(standard_knees),
                    prior_knee_angle_span_deg=read(ROOT/'runs/2026-12-09_robomocap_silhouette_diagnosis/evidence/diagnosis.json')['knee']['spans_deg']['final'],
                    excerpt=dict(frame=frames[previous_worst], seconds=int(ticks[previous_worst])/60000,
                        knee_deg=standard_knees[previous_worst].tolist(),
                        official_reference_knee_deg=reference_knees[previous_worst].tolist())),
        screenshots=stills,videos=videos,exit_status=0))
    print('Rendered and verified official motion and synchronized comparison',flush=True)


if __name__ == '__main__':
    render()
