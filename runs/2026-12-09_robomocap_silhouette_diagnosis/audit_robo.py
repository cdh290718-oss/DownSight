"""Measure RoboMoCap's 90-frame standing render against its raw and official meshes."""
from hashlib import sha256
from pathlib import Path
import sys

import cv2
import numpy as np
import smplx
import torch

from egosmplx_pipeline.io import read, sha, write

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
sys.path.insert(0, str(RUN.parent/'2026-12-09_video004_silhouette_diagnosis'))
from audit import close_to_floor, floor, presentation_track, prominence, ref, src, torso, wrist_width
from detail import draw_in_view, wrist_panel

WORK = ROOT/'outputs/robomocap_10h_3s_20261208'
ARCHIVE = WORK/'standing_smoother_20261209'
OUT = ROOT/'outputs/robomocap_silhouette_diagnosis_20261209'


def knee(j):
    a, b = j[[1, 2]]-j[[4, 5]], j[[7, 8]]-j[[4, 5]]
    cosine = (a*b).sum(axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
    return np.rad2deg(np.arccos(np.clip(cosine,-1,1)))


def torso_pitch(joints):
    directions = joints[[12,15]]-joints[[3,12]]
    return np.rad2deg(np.arctan2(directions[:,2],directions[:,1])).tolist()


def body_before_hands():
    archive = WORK/'body'
    result = {}
    for p in sorted(archive.glob('*/selection.json')):
        receipt = read(p)
        path = p.parent/'selected.npz'
        assert sha(path) == receipt['selected_sha256']
        with np.load(path, allow_pickle=False) as data:
            for row in receipt['rows']:
                assert row['status'] == 'ok'
                i = row['index']
                body = np.vstack([data[key][i].reshape(-1,3) for key in ('body_pose','delta','translation')]
                                 + [np.zeros((30,3),data['body_pose'].dtype)])
                result[row['pair']] = body, dict(global0=data['global0'][i], betas=data['betas'][i])
    return result


def official_reference(rows, frames):
    session = WORK/read(WORK/'window.json')['session']
    path = session/'motions/smplx.npz'
    input_cameras = session/'cameras/poses.npz'
    indices = [row['reference_index'] for row in rows]
    with np.load(path, allow_pickle=False) as data:
        assert data['valid'][indices].all()
        gender = data['gender'].item()
        beta = data['betas']
        root = data['global_orient'][indices]
        parameters = {key:data[key][indices].reshape(len(rows),-1) for key in (
            'global_orient','body_pose','transl','left_hand_pose','right_hand_pose')}
        hands_observed = bool(data['hands_observed'])
        pelvis = data['pelvis'][indices]
        time_delta = np.abs(data['t'][indices]-[row['timestamp_s'] for row in rows])
        assert np.allclose(time_delta*1000, [row['reference_delta_ms'] for row in rows])
    model_path = ROOT.parent/'EgoSMPLX/common/utils/human_model_files/smplx'/f'SMPLX_{gender.upper()}.npz'
    actor = smplx.SMPLX(str(model_path),gender=gender,num_betas=len(beta),
                        use_pca=False,flat_hand_mean=True).eval()
    parameters['betas'] = np.repeat(beta[None],len(rows),axis=0)
    for key,size in (('jaw_pose',3),('leye_pose',3),('reye_pose',3),('expression',10)):
        parameters[key] = np.zeros((len(rows),size),np.float32)
    with torch.no_grad():
        geom = actor(**{key:torch.as_tensor(value,dtype=torch.float32) for key,value in parameters.items()})
        actor_template = (actor.v_template + torch.einsum(
            'k,vck->vc',torch.as_tensor(beta),actor.shapedirs)).numpy()
    v, j = geom.vertices.numpy(), geom.joints.numpy()
    pelvis_residual = np.linalg.norm(j[:,0]-pelvis,axis=1)*1000
    assert pelvis_residual.max() < 2.
    with np.load(input_cameras,allow_pickle=False) as data:
        transform = np.linalg.inv(data['T_world_left_eye'][frames].astype(float))
    return actor, beta, actor_template, v, j, root, parameters['body_pose'], transform, dict(
        motion_sha256=sha(path), camera_pose_sha256=sha(input_cameras), model_sha256=sha(model_path),
        template=gender, beta_count=len(beta), hands_observed=hands_observed,
        max_pelvis_residual_mm=float(pelvis_residual.max()), max_sync_ms=float(time_delta.max()*1000))


def max_span(a):
    return np.ptp(np.percentile(a,[5,95],axis=0),axis=0).tolist()


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    floor.SCALE = 225
    baseline = read(WORK/'comparison.json')
    rows = baseline['rows']
    chest = read(ARCHIVE/'chest_evidence.json')
    track = WORK/'smoothing_20261209/verified_poses.npz'
    assert sha(track) == chest['verified_source_pose_sha256']
    video = ROOT/chest['video']['path']
    assert sha(video) == chest['video']['sha256']
    with np.load(track,allow_pickle=False) as data:
        poses, global0, betas, timestamps, frames, delta, digests = [data[key] for key in
            ('pose','global0','betas','times','frames','heading_delta','pose_sha256')]
    assert frames.tolist() == chest['frames'] == [row['frame'] for row in rows]
    assert np.array_equal(timestamps,[row['timestamp_s'] for row in rows])
    assert digests.tolist() == [row['pose_sha256'] for row in rows]
    assert digests.tolist() == [sha256(p.tobytes()).hexdigest() for p in poses]
    assert not np.any(betas)
    beta = betas[0]
    root0 = ref.model_rot(global0.reshape(-1,3))
    roots = ref.model_rot(poses[:,21]) @ root0
    headings = ref.model_rot(delta) @ root0
    ticks = np.rint((timestamps-timestamps[0])*60000).astype(np.int64)
    assert ticks.tolist() == chest['timing_ticks']
    t = ticks/60000

    model,_ = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face,np.int32)
    parents = layer.parents.numpy()
    rest = (layer.J_regressor@layer.v_template).numpy()
    regions = torso.chest_abdomen(layer.v_template.numpy(),rest)
    patches = np.asarray(read(floor.PATCHES)['neutral_sole_vertex_patches'])
    weights = layer.lbs_weights.numpy()
    forearms = [faces[weights[faces][:,:,[18+i,20+i]].sum(axis=2).mean(axis=1)>=.65] for i in range(2)]
    stages = presentation_track(layer,poses,roots,headings,beta,t,patches,rest,parents)
    smooth, smooth_root, stable, standing, standing_roots, final, final_roots, target, bases, origins, fixed = stages
    assert int(frames[fixed]) == chest['standing_reference_frame']

    actor, actor_beta, actor_template, official_v, official_j, official_root, official_body, transform, reference = (
        official_reference(rows,frames))
    assert np.array_equal(actor.faces,faces) and np.array_equal(actor.parents.numpy(),parents)
    actor_rest = actor.J_regressor.numpy()@actor_template
    neutral_means = layer.pose_mean.numpy().reshape(-1,3)[25:]
    identity = np.repeat(np.eye(3)[None],22,axis=0)
    templates = dict(neutral_zero=prominence(layer.v_template.numpy(),rest,identity,regions),
                     official_shape=prominence(actor_template,actor_rest,identity,regions))

    keys = [p['pair'] for p in read(WORK/'window.json')['pairs']]
    before_hands = body_before_hands()
    raw_vec, final_vec = ref.rotvec(roots), ref.rotvec(final_roots)
    k = int(np.argmax([abs(row['knee_pred_deg']['R']-row['knee_ref_deg']['R']) for row in rows]))
    samples = {fixed, k, 67}
    numbers, images = [], {}
    for i, frame in enumerate(frames):
        key = keys[i]
        pack = dict(global0=final_vec[i],betas=beta)
        raw = poses[i].copy()
        raw[21] = 0
        raw_pack = dict(global0=raw_vec[i],betas=beta)
        raw_v, raw_j = src.mesh(layer,raw,raw_pack)
        final_v, final_j = src.mesh(layer,final[i],pack)
        raw_rot = torso.fk(ref.model_rot(raw[:21]),roots[i],rest,parents)[0]
        final_rot = torso.fk(ref.model_rot(final[i,:21]),final_roots[i],rest,parents)[0]
        official_rot = torso.fk(ref.model_rot(official_body[i].reshape(21,3)),ref.model_rot(official_root[i]),actor_rest,parents)[0]
        fixed_shape = final[i].copy()
        fixed_shape[23:] += neutral_means
        actor_v, actor_j = src.mesh(actor,fixed_shape,dict(global0=final_vec[i],betas=actor_beta))
        zero = final[i].copy()
        zero[19:21] = 0.
        zero_v, zero_j = src.mesh(layer,zero,pack)
        assert np.max(abs(zero_j[:22]-final_j[:22])) < 1e-6
        body, body_pack = before_hands[key]
        body_mesh = src.mesh(layer,body,body_pack)
        wrist_stages = {name:np.rad2deg(np.linalg.norm(value[19:21],axis=1)).tolist() for name,value in (
            ('body_before_hand',body),('v10h',raw),('filter_45ms',smooth[i]),
            ('torso',stable[i]),('standing',standing[i]),('final',final[i]))}
        knee_raw, knee_final, knee_ref = knee(raw_j), knee(final_j), knee(official_j[i])
        assert np.allclose(knee_raw,list(rows[i]['knee_pred_deg'].values()),atol=.005)
        assert np.allclose(knee_ref,list(rows[i]['knee_ref_deg'].values()),atol=.005)
        raw_basis = bases[i]
        official_camera_j = official_j[i]@transform[i,:3,:3].T
        numbers.append(dict(frame=int(frame),clip_s=float(t[i]),dataset_s=float(timestamps[i]),
            matched=rows[i]['matched_hands'],status=rows[i]['status'],
            torso_mm=dict(raw=prominence(raw_v,raw_j,raw_rot,regions),
                          final=prominence(final_v,final_j,final_rot,regions),
                          official_shape_same_pose=prominence(actor_v,actor_j,final_rot,regions),
                          official=prominence(official_v[i],official_j[i],official_rot,regions)),
            pitch_deg=dict(before_hand=torso_pitch(body_mesh[1]@raw_basis),
                           raw=torso_pitch(raw_j@raw_basis),final=torso_pitch(final_j),
                           official=torso_pitch(official_camera_j@raw_basis)),
            wrist_deg=wrist_stages,wrist_min_mm=dict(before_hand=wrist_width(*body_mesh,forearms),
              raw=wrist_width(raw_v,raw_j,forearms),final=wrist_width(final_v,final_j,forearms),
              diagnostic_wrist_zero=wrist_width(zero_v,zero_j,forearms)),
            knee_deg=dict(raw=knee_raw.tolist(), final=knee_final.tolist(), official=knee_ref.tolist())))

        final_display = close_to_floor(final_v, patches, target)
        panel = torso.render_panel(final_display,faces,patches,'Standing gesture')
        okay,jpg = cv2.imencode('.jpg',panel,[cv2.IMWRITE_JPEG_QUALITY,94])
        assert okay and jpg.tobytes() == (ARCHIVE/'frames'/f'{key}.jpg').read_bytes(), key
        if i in samples:
            to_floor = lambda v: close_to_floor(v,patches,target)
            official_camera = official_v[i]@transform[i,:3,:3].T+transform[i,:3,3]
            images[key] = [
                (f'Clip {t[i]:.2f}s  Raw v10h',to_floor((raw_v-origins[i])@bases[i])),
                ('Delivered standing',final_display),
                ('Official shape  /  Same pose',to_floor(actor_v)),
                ('Official shape and pose',to_floor((official_camera-origins[i])@bases[i])),
            ]

    for key,sample in images.items():
        panels = [torso.render_panel(v,faces,patches,label)[:,floor.W:] for label,v in sample]
        assert cv2.imwrite(str(OUT/f'{key}_side.jpg'),np.hstack(panels))

    fields = ('body_before_hand','v10h','filter_45ms','torso','standing','final')
    wrists = np.asarray([[r['wrist_min_mm'][s] for s in ('before_hand','raw','final','diagnostic_wrist_zero')]
                         for r in numbers])
    bad = wrists[:,:3] < .75*wrists[:,3,None,:]
    index = np.unravel_index(np.argmin(wrists[:,2]/wrists[:,3]),(len(rows),2))
    i,side = index
    pack = dict(global0=final_vec[i],betas=beta)
    v,j = src.mesh(layer,final[i],pack)
    isolated = final[i].copy()
    isolated[19:21] = 0.
    isolated_v,isolated_j = src.mesh(layer,isolated,pack)
    arm = [18+side,20+side]+list(range(25+15*side,40+15*side))
    hand_faces = faces[weights[faces][:,:,arm].sum(axis=2).mean(axis=1)>=.66]
    img,basis = wrist_panel(v,hand_faces,j,side,f"Clip {t[i]:.2f}s  Final {wrists[i,2,side]:.1f} mm")
    control = draw_in_view(isolated_v,hand_faces,isolated_j[20+side],basis,
                           f"Wrist rotation zeroed  {wrists[i,3,side]:.1f} mm")
    assert cv2.imwrite(str(OUT/'wrist_detail.jpg'),np.hstack([img,control]))

    torso_mm = {s:np.asarray([r['torso_mm'][s] for r in numbers]) for s in numbers[0]['torso_mm']}
    knees = {s:np.asarray([r['knee_deg'][s] for r in numbers]) for s in numbers[0]['knee_deg']}
    report = dict(frame_count=len(frames), input_sha256=sha(track), video_sha256=sha(video),
        all_jpeg_frames_exact=True, fit_beta=beta.tolist(), reference=reference,
        torso_rest_mm=templates, torso_medians_mm={s:np.median(a,axis=0).tolist() for s,a in torso_mm.items()},
        torso_delta_median_mm={s:np.median(torso_mm[s]-torso_mm['raw'],axis=0).tolist()
                               for s in ('final','official_shape_same_pose')},
        torso_spans_mm={s:max_span(a) for s,a in torso_mm.items()},
        pitch_median_deg={s:np.median([r['pitch_deg'][s] for r in numbers],axis=0).tolist()
                          for s in numbers[0]['pitch_deg']},
        wrist=dict(frames_by_stage=dict(zip(('before_hand','v10h','final'),np.any(bad,axis=2).sum(axis=0).tolist())),
            wrists_by_stage=dict(zip(('before_hand','v10h','final'),bad.sum(axis=0).tolist())),
            oriented_angles_p95_deg={s:np.percentile([r['wrist_deg'][s] for r in numbers],95,axis=0).tolist() for s in fields},
            final_thin_matched_count=sum(side in row['matched'] for row, thin in zip(numbers,bad[:,2])
                                        for side,use in zip(('left','right'),thin) if use),
            stage_examples=dict(worst=dict(side=('left','right')[side],**numbers[i]))),
        knee=dict(spans_deg={s:max_span(a) for s,a in knees.items()},
            mean_abs_error_deg={s:np.mean(abs(a-knees['official']),axis=0).tolist()
                                for s,a in knees.items() if s!='official'},
            peak_original_right_error=numbers[k]),
        sample_images={key:str((OUT/f'{key}_side.jpg').relative_to(ROOT)) for key in images},
        exit_status=0)
    write(OUT/'diagnosis.json',report)
    write(OUT/'frames.json',numbers)
    print('Rebuilt all delivered JPEGs exactly. Measured torso, wrists and knees.',flush=True)


if __name__ == '__main__':
    main()
