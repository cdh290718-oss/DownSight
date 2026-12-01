"""Read back the actual neutral-template OBJ and compare the archived D v3 arm chains."""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from egosmplx_pipeline.io import read, sha, write

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT / 'outputs/dv3_neutral_obj_20261201'
ARCHIVE = ROOT / 'outputs/video34_dv3_wrist_gated_20261129/fit/1'
sys.path.insert(0,str(RUN.parent/'2026-12-01_video004_shoulder_hinge'))
from geometry_terms import gate, mat, src, ShoulderSurface, proj, as_t

CHAINS = {'L': [16,18,20], 'R': [17,19,21]}
COLORS = {'L':(241,155,25), 'R':(40,100,241)}
KEY = 'v004_09'


def export(name, state, faces):
    vertices, joints = state
    path = OUT / f'{name}.obj'
    with path.open('x') as f:
        f.write('# Standard SMPL-X neutral model, metres\n' if name=='dv3_neutral' else
                '# Video 004, pair 09, cam3 CV camera coordinates, metres\n')
        np.savetxt(f,vertices,fmt='v %.9f %.9f %.9f')
        np.savetxt(f,faces+1,fmt='f %d %d %d')
    loaded, topology = src.load_obj(path)
    error = float(abs(loaded-vertices).max())
    assert np.array_equal(faces,topology) and error < 1e-8
    return (loaded,joints),dict(file=path.name,sha256=sha(path),max_readback_error_m=error)


def pin_chains(image, joints, basis, center, scale):
    xy = np.rint((joints @ basis-center)[:,:2] * [scale,-scale] + [175,240]).astype(int)
    for side, chain in CHAINS.items():
        color = COLORS[side]
        pts = xy[chain]
        for a,b in zip(pts[:-1],pts[1:]):
            cv2.line(image,tuple(a),tuple(b),(30,30,30),6,cv2.LINE_AA)
            cv2.arrowedLine(image,tuple(a),tuple(b),color,3,cv2.LINE_AA,tipLength=.20)
        for name,point in zip(('S','E','W'),pts):
            cv2.circle(image,tuple(point),5,(35,35,35),-1,cv2.LINE_AA)
            cv2.circle(image,tuple(point),4,color,-1,cv2.LINE_AA)
            text = side+name
            p = tuple(point+[-10,-10])
            cv2.putText(image,text,p,cv2.FONT_HERSHEY_SIMPLEX,.45,(245,245,245),3,cv2.LINE_AA)
            cv2.putText(image,text,p,cv2.FONT_HERSHEY_SIMPLEX,.45,(28,28,28),1,cv2.LINE_AA)
    return image


def panel(state,faces,basis,center,scale,label,annotate):
    v,j = state
    im = src.free_render(v,faces,basis,center,scale)
    if annotate:
        pin_chains(im,j,basis,center,scale)
    im = cv2.copyMakeBorder(im,32,0,0,0,cv2.BORDER_CONSTANT,value=src.DARK)
    cv2.putText(im,label,(10,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(245,245,245),1,cv2.LINE_AA)
    return im


def framing(states,basis):
    all_points = np.concatenate([s[0]@basis for s in states])
    return (all_points.max(0)+all_points.min(0))/2, min(310/np.ptp(all_points[:,0]),425/np.ptp(all_points[:,1]))


def save(name,picture):
    path = RUN/'assets'/f'{name}.jpg'
    ok,jpeg = cv2.imencode('.jpg',picture,[cv2.IMWRITE_JPEG_QUALITY,95])
    assert ok
    with path.open('xb') as f:
        f.write(jpeg.tobytes())
    assert cv2.imread(str(path)).shape==picture.shape
    return dict(file=f'assets/{path.name}',sha256=sha(path),size=list(picture.shape[1::-1]))


def arm_lengths(j):
    return {side:(1000*np.linalg.norm(np.diff(j[chain],axis=0),axis=1)).tolist() for side,chain in CHAINS.items()}


def opening(j):
    angles = {}
    for side,chain in CHAINS.items():
        a,b = np.diff(j[chain],axis=0)
        angles[side] = float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a,b)),a@b)))
    return angles


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model, camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face,np.int32)
    neutral_pose = np.zeros((53,3),dtype=np.float32)
    zero_pack = dict(global0=np.zeros(3,dtype=np.float32),betas=np.zeros(10,dtype=np.float32))
    neutral, neutral_obj = export('dv3_neutral',src.mesh(layer,neutral_pose,zero_pack),faces)
    bare = layer.v_template.detach().numpy()
    rest = (layer.J_regressor@layer.v_template).detach().numpy()
    assert np.max(abs(neutral[1][:22]-rest[:22])) < 2e-6

    cases, fits = gate.inputs()
    case = cases[KEY]
    base = read(gate.RUN/'evidence/inputs.json')
    assert [sha(p) for p in gate.cameras()]==base['cameras']
    row = case['row']
    init_path = ARCHIVE/'initialization.json'
    initial = read(init_path)
    i = next(i for i,id_ in enumerate(initial['ids']) if id_[0]==KEY)
    active,delta,translation,shape = [np.asarray(v[i],dtype=np.float32) for v in initial['initial_parameters']]
    assert not active.any() and not shape.any() and not delta.any()
    pack = dict(global0=np.asarray(initial['global0'][i],dtype=np.float32),betas=zero_pack['betas'])
    assert np.array_equal(pack['global0'],case['pack']['global0'])
    fixed_pose = neutral_pose.copy()
    fixed_pose[21:23] = [delta,translation]
    rigid, rigid_obj = export('v004_09_before_projection_fit',src.mesh(layer,fixed_pose,pack),faces)
    assert np.linalg.norm(rigid[1][15]-row['head_position']) < 2e-6
    body_path = ARCHIVE/'budget_20000.npz'
    with np.load(body_path) as fit:
        assert np.array_equal(fit['global0'][i],pack['global0']) and not fit['betas'][i].any()
        adam = np.vstack((fit['body_pose'][i],fit['delta'][i],fit['translation'][i],neutral_pose[23:]))
    intermediate = src.mesh(layer,adam,pack)
    fitted, fit_obj = export('v004_09_original_dv3',src.mesh(layer,case['body'],case['pack']),faces)
    selection = read(ARCHIVE/'selected.json')[i]
    assert selection['pair']==KEY
    lengths = {k:arm_lengths(s[1]) for k,s in [('neutral',neutral),('initial',rigid),
                                             ('adam_best',intermediate),('dv3',fitted)]}
    vals = np.asarray([[v for v in s.values()] for s in lengths.values()])
    spread = float(np.ptp(vals,axis=0).max())
    assert spread<.01

    parts = proj.groups(layer,faces)
    surface = ShoulderSurface(faces,parts,bare,rest,neutral[0])
    shoulder = {}
    for key,state in [('neutral',neutral),('initial',rigid),('adam_best',intermediate),('dv3',fitted)]:
        v = as_t(state[0])
        hits = surface.hits(v)
        shoulder[key] = int(len(hits))
    baseline_report = read(RUN.parent/'2026-12-01_video004_shoulder_hinge/evidence/cases'/f'{KEY}.json')
    assert shoulder['dv3']==sum(s['count'] for s in baseline_report['variants']['original']['shoulder'].values())

    front,side,oblique = [mat([0.,np.deg2rad(a),0.]) for a in (0.,90.,35.)]
    standard = []
    for tag,view,annotate in [('Neutral | front',front,False),('Neutral | side',side,False),
                              ('Neutral | shoulder-elbow-wrist',oblique,True)]:
        center,scale = framing([neutral],view)
        standard.append(panel(neutral,faces,view,center,scale,tag,annotate))
    views = {'neutral':save('dv3_neutral',np.hstack(standard))}

    base_rotation = mat(pack['global0'])
    lineup = [rigid, intermediate, fitted]
    columns = ['Initial body | rigid placement','Best Adam checkpoint','Selected D v3']
    stage = []
    for view in (base_rotation,base_rotation@mat([0.,np.deg2rad(65.),0.])):
        center,scale = framing(lineup,view)
        stage.append(np.hstack([panel(state,faces,view,center,scale,label,True)
                                for state,label in zip(lineup,columns)]))
    views['stages'] = save('v004_09_fit_stages',np.vstack(stage))

    row_comparison = {}
    for tag,state in [('initial',rigid),('adam_best',intermediate),('dv3',fitted)]:
        j = state[1]
        residual = {}
        for e,(camera_file,T) in enumerate(zip(gate.cameras(),case['views'])):
            cam = camera(camera_file)
            selected = {p['name']:p for p in row['points'] if p['native_index'] in [16,17,18,19,20,21] and p['valid'][e]}
            residual[f'cam{3+e}'] = {}
            for name,pt in selected.items():
                xyz = j[pt['native_index']]@T[:3,:3].T+T[:3,3]
                residual[f'cam{3+e}'][name] = float(np.linalg.norm(cam.world2camera(xyz[None])[0]-pt['xy'][e])) if xyz[2]>0 else None
        row_comparison[tag] = residual

    write(RUN/'evidence/results.json',dict(frame=KEY, vertices=len(fitted[0]),faces=len(faces),
          neutral_body_betas_zero=True,neutral_body_pose_zero=True,flat_hand_mean=bool(layer.flat_hand_mean),
          neutral_template_joint_max_gap_mm=float(1000*abs(neutral[1][:22]-rest[:22]).max()),
          arms_mm=lengths, arm_length_max_change_mm=spread,
          elbow_bending_deg={k:opening(s[1]) for k,s in [('neutral',neutral),('initial',rigid),
                                                        ('adam_best',intermediate),('dv3',fitted)]},
          shoulder_intersection_pairs=shoulder, arm_reprojection_px=row_comparison,
          chosen_dv3=selection['selected'][-1],init_head_residual_mm=float(1000*np.linalg.norm(rigid[1][15]-row['head_position'])),
          neutral_vs_raw_template_max_vertex_difference_mm=float(1000*abs(neutral[0]-bare).max()),
          sources=dict(initialization_sha256=sha(init_path), adam_archive_sha256=sha(body_path),
             input_sha256=base['shards']['1'], body_fit_sha256=fits[1]['selected_sha256']),
          obj=dict(neutral=neutral_obj, initial=rigid_obj, dv3=fit_obj),assets=views,exit_status=0))
    print('Rendered neutral OBJ and three fitting checkpoints for',KEY,flush=True)


if __name__=='__main__':
    main()
