"""Render the full official-pose elbow correction and check the wrists."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import smplx
from smplx.lbs import batch_rigid_transform, batch_rodrigues
import torch

from egosmplx_pipeline.io import read, sha, write

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
spec = spec_from_file_location('official_elbow_diagnosis',
    ROOT/'runs/2026-12-09_robomocap_official_elbow_diagnosis/audit_elbow.py')
audit = module_from_spec(spec)
spec.loader.exec_module(audit)
source = audit.reference
torso, floor = source.torso, source.floor
skin = torso.module('archived_wrist_skinning',ROOT/'runs/2026-11-29_video004_local_wrist_skinning/audit.py')
sys.path.insert(0,str(ROOT/'runss/2026-12-02_golden_d_v9h'))
from collision_cpu import intersections
from audit_robo import wrist_width

OUT = ROOT/'outputs/robomocap_official_elbow_video_20261209'
CHAINS = ((16,18,20),(17,19,21))


def untwist(pose, axes):
    n = len(pose['body_pose'])
    angles = Rotation.from_rotvec(pose['body_pose'].reshape(-1,3)).as_quat().reshape(n,21,4)
    body = pose['body_pose'].copy().reshape(n,21,3)
    raw = body.copy()
    signed = np.zeros((n,2))
    palm_error = 0.
    for i in range(n):
        for side,(_,elbow,wrist) in enumerate(CHAINS):
            q = angles[i,elbow-1]
            swing,twist = audit.split_axis(q,axes[side])
            relative = Rotation.from_quat(angles[i,wrist-1])
            body[i,elbow-1] = swing.as_rotvec()
            body[i,wrist-1] = (twist*relative).as_rotvec()
            signed[i,side] = twist.as_rotvec()@axes[side]
            before = Rotation.from_quat(q)*relative
            after = Rotation.from_rotvec(body[i,elbow-1])*Rotation.from_rotvec(body[i,wrist-1])
            palm_error = max(palm_error, float((before.inv()*after).magnitude()))
    assert palm_error<1e-6
    fixed = dict(pose,body_pose=body.reshape(n,63))
    proxy = body.copy()
    proxy[:,19:21] = raw[:,19:21]
    return fixed,dict(pose,body_pose=proxy.reshape(n,63)),np.unwrap(signed,axis=0),float(np.rad2deg(palm_error))


def surface_blend(model, pose, proxy, raw_full_pose, joints, angles, direct, rest, axes):
    """Spread the roll along the forearm and keep the diagnosed elbow surface."""
    n = len(joints)
    template = model.v_template.numpy().astype(float)
    weights = model.lbs_weights.numpy().astype(float)
    _,_,proxy_pose = audit.forward(model,proxy)
    with torch.no_grad():
        rotations = batch_rodrigues(raw_full_pose.reshape(-1,3)).reshape(n,-1,3,3)
        proxy_r = batch_rodrigues(proxy_pose.reshape(-1,3)).reshape(n,-1,3,3)
        offset = ((proxy_r[:,1:]-torch.eye(3)).reshape(n,-1)@model.posedirs).reshape(n,-1,3).numpy()
        _,transforms = batch_rigid_transform(rotations,torch.as_tensor(rest,dtype=torch.float32)[None].expand(n,-1,-1),
                                             model.parents)
    result = direct.astype(float).copy()
    supports = []
    for side,(_,e,w) in enumerate(CHAINS):
        length = np.linalg.norm(rest[w]-rest[e])
        position = ((template-rest[e])@axes[side])/length
        own = weights[:,[e,w,*range(25+15*side,40+15*side)]].sum(axis=1)
        blend = skin.ease((position-.24)/.11)*skin.ease((1.22-position)/.13)*skin.ease((own-.60)/.35)
        use = blend>0
        supports.append(use)
        ramp = skin.ease((position[use]-.25)/.56)
        for i in range(n):
            axis = torso.unit(joints[i,w]-joints[i,e])
            center = joints[i,e]-pose['transl'][i]
            differential = Rotation.from_rotvec(((ramp-1.)*angles[i,side])[:,None]*axis)
            patch = skin.dqs(template[use]+offset[i,use],weights[use],transforms[i].numpy(),e,
                             (differential,center))+pose['transl'][i]
            result[i,use] += blend[use,None]*(patch-result[i,use])
    return result,supports


def collision_count(vertices, faces, patches):
    pairs = intersections(vertices,faces)
    return [len(pairs),*[int(np.any(mask[pairs],axis=1).sum()) for mask in patches]]


def p05(x):
    return np.percentile(x,5,axis=0).tolist()


def reconstruct():
    verification = read(audit.SOURCE/'verification.json')
    source_video = verification['videos']['official_pose_zero_beta']
    assert sha(ROOT/source_video['path']) == source_video['sha256']
    rows = read(source.WORK/'comparison.json')['rows']
    frames = [r['frame'] for r in rows]
    ticks = np.asarray(verification['timing_ticks'],dtype=np.int64)
    end = source_video['stream']['duration_ts']
    assert frames == verification['frames'] and len(frames)==len(ticks)==90
    session = source.WORK/read(source.WORK/'window.json')['session']
    world,joints,faces,pose,_,inputs = audit.standard_motion(session,rows,frames)
    assert inputs['motion_sha256'] == verification['source']['motion_sha256']
    weight_path = ROOT.parent/'EgoSMPLX/common/utils/human_model_files/smplx/SMPLX_NEUTRAL.npz'
    assert sha(weight_path) == verification['source']['neutral_sha256']
    model = smplx.SMPLX(str(weight_path),gender='neutral',num_betas=10,
                        flat_hand_mean=True,use_pca=False).eval()
    template = model.v_template.numpy().astype(float)
    rest = model.J_regressor.numpy()@template
    weights = model.lbs_weights.numpy()
    axes = [torso.unit(rest[w]-rest[e]) for _,e,w in CHAINS]
    fixed,proxy,roll,palm_error = untwist(pose,axes)
    exact,exact_j,_ = audit.forward(model,fixed)
    recovered,recovered_j,full = audit.forward(model,pose)
    assert np.max(abs(recovered-world))<1e-7 and np.max(abs(recovered_j-joints))<1e-7
    joint_error = float(np.max(np.linalg.norm(exact_j[:,:55]-joints[:,:55],axis=-1))*1000)
    assert joint_error<.001
    assert np.array_equal(pose['left_hand_pose'],fixed['left_hand_pose'])
    assert np.array_equal(pose['right_hand_pose'],fixed['right_hand_pose'])
    repaired,supports = surface_blend(model,pose,proxy,full,joints,roll,exact,rest,axes)

    elbow = [[audit.LOOPS.section(template,faces,rest[e],a,0.)] for (_,e,_),a in zip(CHAINS,axes)]
    forearms = [faces[weights[faces][:,:,[e,w]].sum(axis=2).mean(axis=1)>=.65] for _,e,w in CHAINS]
    wrist_faces = [np.any(mask[faces],axis=1) for mask in supports]
    source_sections = read(ROOT/'runs/2026-12-09_robomocap_official_elbow_diagnosis/evidence/elbow_centers.json')
    assert [r['frame'] for r in source_sections]==frames
    meshes = dict(original=world,elbow_transfer=exact,wrist_blend=repaired)
    measurements = []
    for i,frame in enumerate(frames):
        out = dict(frame=frame, clip_s=int(ticks[i])/60000)
        for name,mesh in meshes.items():
            v = mesh[i]
            elbow_sizes = [a[0][0] for a in audit.measures(audit.contours(v,elbow))]
            exact_measure = dict(original='official',elbow_transfer='twist_removed').get(name)
            if exact_measure:
                expected=[e[0] for e in source_sections[i]['sections'][exact_measure]]
                assert np.allclose(elbow_sizes,expected,atol=.001)
            out[name] = dict(elbow_mm=elbow_sizes,wrist_mm=wrist_width(v,joints[i],forearms),
                             crossings=collision_count(v,faces,wrist_faces))
        measurements.append(out)
    summary=dict(frames=frames,seconds=end/60000,source_video_sha256=source_video['sha256'],
        neutral_sha256=inputs['neutral_sha256'], source_motion_sha256=inputs['motion_sha256'],
        same_elbow_section_as_diagnosis=True,joint_error_max_mm=joint_error,palm_error_max_degrees=palm_error)
    for name in meshes:
        summary[name] = {}
        for metric in ('elbow_mm','wrist_mm','crossings'):
            a=np.asarray([row[name][metric] for row in measurements])
            summary[name][metric] = dict(median=np.median(a,axis=0).tolist(),p05=p05(a))
    write(OUT/'geometry.json',summary)
    write(OUT/'frames.json',measurements)
    print('Measured the exact elbow repair and the wrist-blended surface over 90 frames.',flush=True)
    return meshes,faces,frames,ticks,end,verification,summary


def encode_videos(meshes,faces,frames,ticks,end,verification,summary):
    for group in ('exact','repaired','comparison'):
        (OUT/group).mkdir(exist_ok=True)
    basis = np.asarray(verification['floor']['basis'])
    origin = np.asarray(verification['floor']['origin_in_view_m'])
    floor.SCALE = verification['floor']['scale_px_per_m']
    patches = np.asarray(read(floor.PATCHES)['neutral_sole_vertex_patches'])
    paths = {name:[] for name in ('exact','repaired','comparison')}
    matches = 0
    for i,num in enumerate(frames):
        key=f'robo{num:04d}'
        original = torso.render_panel(meshes['original'][i]@basis-origin,faces,patches,'Official pose - zero beta')
        ok,jpeg=cv2.imencode('.jpg',original,[cv2.IMWRITE_JPEG_QUALITY,94])
        assert ok and jpeg.tobytes()==(audit.SOURCE/'official_frames'/f'{key}.jpg').read_bytes()
        matches+=1
        exact = torso.render_panel(meshes['elbow_transfer'][i]@basis-origin,faces,patches,'Elbow twist removed')
        repaired = torso.render_panel(meshes['wrist_blend'][i]@basis-origin,faces,patches,'Elbow and wrist')
        pair = np.hstack((original,repaired))
        for name,image in (('exact',exact),('repaired',repaired),('comparison',pair)):
            location=OUT/name/f'{key}.jpg'
            assert cv2.imwrite(str(location),image,[cv2.IMWRITE_JPEG_QUALITY,94])
            paths[name].append(location)
        if num in (172,215):
            still=OUT/f'{key}_comparison.jpg'
            assert cv2.imwrite(str(still),pair,[cv2.IMWRITE_JPEG_QUALITY,94])
            summary.setdefault('screenshots',{})[key]=dict(path=str(still.relative_to(ROOT)),sha256=sha(still))
    encoder = torso.module('official_elbow_video_encoder',ROOT/'runs/2026-12-02_video003_v8h_temporal/encode.py')
    encoder.OUT = OUT
    ff=Path(read(ROOT/'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    videos = {}
    for name,label,width in (('exact','robomocap_official_elbow_exact',860),
                             ('repaired','robomocap_official_elbow_repaired',860),
                             ('comparison','robomocap_official_elbow_comparison',1720)):
        result=encoder.encode(ff,label,paths[name],ticks,end)
        assert (result['stream']['width'],result['stream']['height'])==(width,582)
        videos[name]=result
    summary.update(videos=videos,exact_source_frames=matches,exit_status=0)
    write(OUT/'verification.json',summary)
    print('Verified the three synchronized complete clips.',flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    encode_videos(*reconstruct())
