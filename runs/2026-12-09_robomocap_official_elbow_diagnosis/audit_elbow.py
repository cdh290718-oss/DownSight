"""Track identical elbow contours in the official-pose render and diagnostic controls."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import smplx
from smplx.lbs import lbs
import torch

from egosmplx_pipeline.io import read, sha, write

ROOT = Path(__file__).resolve().parents[2]
prior_render = ROOT/'runs/2026-12-09_robomocap_official_pose_standard_shape/render.py'
spec = spec_from_file_location('archived_robomocap_reference',prior_render)
reference = module_from_spec(spec)
spec.loader.exec_module(reference)
WORK, torso, standard_motion = reference.WORK, reference.torso, reference.standard_motion

OUT = ROOT/'outputs/robomocap_official_elbow_diagnosis_20261209'
SOURCE = ROOT/'outputs/robomocap_official_pose_standard_shape_20261209'
LOOPS = torso.module('elbow_material_loops',ROOT/'runs/2026-11-29_video004_wrist_geometry/audit.py')
OFFSETS = (-40,-20,0,20,40)


def split_axis(q,axis):
    around = (q[:3]@axis)*axis
    rotation = Rotation.from_quat(np.r_[around,q[3]])
    return Rotation.from_quat(q)*rotation.inv(), rotation


def forward(model, pose, correction=True):
    parameters = {key:torch.as_tensor(value,dtype=torch.float32) for key,value in pose.items()}
    with torch.no_grad():
        out = model(**parameters,return_full_pose=True)
        if correction:
            return out.vertices.numpy(),out.joints.numpy(),out.full_pose
        mesh,_ = lbs(parameters['betas'],out.full_pose,model.v_template,model.shapedirs[:,:,:10],
                     torch.zeros_like(model.posedirs),model.J_regressor,model.parents,model.lbs_weights)
        return (mesh+parameters['transl'][:,None,:]).numpy(), out.joints.numpy(), out.full_pose


def contours(mesh, cuts):
    return [[LOOPS.contour(mesh,cut) for cut in side] for side in cuts]


def measures(polygons):
    result = [[LOOPS.metrics(ring) for ring in side] for side in polygons]
    return [[[ring['equivalent_diameter_mm'],ring['minor_span_mm']] for ring in side] for side in result]


def close_up(mesh, faces, center, basis, ring, title):
    q = (mesh-center)@basis
    uv = np.rint(16*(q[:,:2]*[1150,-1150]+[162,147])).astype(np.int32)
    tris = q[faces]
    normal = np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0])
    normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
    shade = np.clip(158+68*(normal@np.array([-.23,.62,.75])),91,231).astype(int)
    img = np.full((308,324,3),246,np.uint8)
    for i in np.argsort(tris[:,:,2].mean(1)):
        cv2.fillConvexPoly(img,uv[faces[i]],(int(shade[i]),)*3,lineType=cv2.LINE_AA,shift=4)
    line = np.rint(((ring-center)@basis)[:,:2]*[1150,-1150]+[162,147]).astype(np.int32)
    cv2.polylines(img,[line],True,(55,120,185),1,cv2.LINE_AA)
    img[:32] = 34
    cv2.putText(img,title,(11,21),cv2.FONT_HERSHEY_SIMPLEX,.51,(245,)*3,1,cv2.LINE_AA)
    return img


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    verify = read(SOURCE/'verification.json')
    delivered = verify['videos']['official_pose_zero_beta']
    assert sha(ROOT/delivered['path']) == delivered['sha256']
    rows = read(WORK/'comparison.json')['rows']
    frames = [r['frame'] for r in rows]
    assert frames == verify['frames'] and len(frames) == 90
    session = WORK/read(WORK/'window.json')['session']
    world,joints,faces,pose,_,source = standard_motion(session,rows,frames)

    weights = ROOT.parent/'EgoSMPLX/common/utils/human_model_files/smplx/SMPLX_NEUTRAL.npz'
    assert sha(weights) == source['neutral_sha256']
    model = smplx.SMPLX(str(weights),gender='neutral',num_betas=10,
                        flat_hand_mean=True,use_pca=False).eval()
    template = model.v_template.numpy().astype(float)
    rest = model.J_regressor.numpy()@template
    surface_weights = model.lbs_weights.numpy()
    chain = [(16,18,20),(17,19,21)]
    distal = [torso.unit(rest[w]-rest[e]) for s,e,w in chain]
    cuts = [[LOOPS.section(template,faces,rest[e],axis,mm) for mm in OFFSETS]
            for (_,e,_),axis in zip(chain,distal)]
    arm_faces = [faces[surface_weights[faces][:,:,list(ids)].sum(axis=2).mean(axis=1)>.65] for ids in chain]
    straight = dict(pose,body_pose=pose['body_pose'].copy().reshape(len(frames),21,3))
    untwisted = dict(pose,body_pose=pose['body_pose'].copy().reshape(len(frames),21,3))
    original = Rotation.from_rotvec(pose['body_pose'].reshape(-1,3)).as_quat().reshape(len(frames),21,4)
    angles = np.zeros((len(frames),2,2))
    for i in range(len(frames)):
        for side,(_,elbow,wrist) in enumerate(chain):
            q = original[i,elbow-1]
            swing,twist = split_axis(q,distal[side])
            angles[i,side] = np.rad2deg([swing.magnitude(),twist.magnitude()])
            straight['body_pose'][i,elbow-1] = 0.
            untwisted['body_pose'][i,elbow-1] = swing.as_rotvec()
            untwisted['body_pose'][i,wrist-1] = (twist*Rotation.from_quat(original[i,wrist-1])).as_rotvec()
            received = swing*Rotation.from_rotvec(untwisted['body_pose'][i,wrist-1])
            target = Rotation.from_quat(q)*Rotation.from_quat(original[i,wrist-1])
            assert (received.inv()*target).magnitude() < 1e-6
    for payload in (straight,untwisted):
        payload['body_pose'] = payload['body_pose'].reshape(len(frames),63)

    full, check_j,_ = forward(model,pose)
    assert np.max(abs(full-world))<1e-7 and np.max(abs(check_j-joints))<1e-7
    straight_mesh,_,_ = forward(model,straight)
    untwisted_mesh,untwisted_j,_ = forward(model,untwisted)
    difference = float(np.max(np.linalg.norm(untwisted_j[:,:22]-joints[:,:22],axis=-1))*1000)
    assert difference < .001
    linear,_,_ = forward(model,pose,correction=False)
    meshes = dict(official=world, rotation_zero=straight_mesh, twist_removed=untwisted_mesh,
                  linear_only=linear)
    sizes = {name:np.asarray([measures(contours(mesh,cuts)) for mesh in variety])
             for name,variety in meshes.items()}
    center = OFFSETS.index(0)
    ratio = sizes['official'][:,:,center,0]/sizes['rotation_zero'][:,:,center,0]
    details=[]
    strips=[]
    extremes={}
    for side,(s,e,w) in enumerate(chain):
        i = int(np.argmin(ratio[:,side]))
        extremes[('left','right')[side]] = dict(frame=frames[i],clip_s=verify['timing_ticks'][i]/60000,
            swing_deg=angles[i,side,0],axial_twist_deg=angles[i,side,1],
            equivalent_diameter_mm={key:v[i,side,center,0] for key,v in sizes.items()},
            narrow_width_mm={key:v[i,side,center,1] for key,v in sizes.items()})
        along = torso.unit(torso.unit(joints[i,s]-joints[i,e])+torso.unit(joints[i,e]-joints[i,w]))
        contour = contours(world[i],cuts)[side][center]
        delta = contour-contour.mean(0)
        right = np.linalg.svd(delta,full_matrices=False)[2][1]
        across = torso.unit(right-along*(along@right))
        basis = np.stack([across,along,np.cross(across,along)],axis=1)
        strips.append(np.hstack([close_up(meshes[key][i],arm_faces[side],joints[i,e],basis,
            contours(meshes[key][i],cuts)[side][center],f'{label}  {sizes[key][i,side,center,0]:.1f} mm')
            for key,label in (('official','Official pose'),('twist_removed','Twist removed'),
                              ('rotation_zero','Elbow rotation zero'))]))
    for i,frame in enumerate(frames):
        details.append(dict(frame=frame,s=verify['timing_ticks'][i]/60000,
                            swing_and_twist_deg=angles[i].tolist(),
                            sections={key:v[i].tolist() for key,v in sizes.items()}))
    preview=OUT/'elbow_comparison.jpg'
    assert cv2.imwrite(str(preview),np.vstack(strips))
    summary = dict(frame_count=len(frames),offsets_mm=list(OFFSETS),
        arm_order=['left','right'],section_metrics=['equivalent_diameter_mm','narrow_width_mm'],
        source_video_sha256=delivered['sha256'],source_motion_sha256=source['motion_sha256'],neutral_sha256=sha(weights),
        median_sections={key:np.median(v,axis=0).tolist() for key,v in sizes.items()},
        thin_over_quarter_by_side=(ratio<.75).sum(axis=0).tolist(),
        fraction_of_control_at_center=np.percentile(ratio,[5,50,95],axis=0).tolist(),
        swing_and_twist_median_deg=np.median(angles,axis=0).tolist(),extremes=extremes,
        max_body_joint_motion_mm_after_removing_twist=difference,preview_sha256=sha(preview),exit_status=0)
    write(OUT/'summary.json',summary)
    write(OUT/'frames.json',details)
    print('Measured 90 frames and all control conditions.',flush=True)


if __name__ == '__main__':
    main()
