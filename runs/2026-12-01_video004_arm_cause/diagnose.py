"""Isolate elbow swivel, axis-roll ambiguity, and the standard skin deformation."""
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from egosmplx_pipeline.io import read, write, sha
from audit_helpers import Context, CHAINS, ARM_IDS, unit, project, triangulate
from geometry_terms import as_t, mat, rv
from sample import RESULTS,RUN,KEY

sys.path.insert(0,str(RUN.parent/'2026-12-01_dv3_neutral_obj'))
from render_obj import panel, framing
from search import turns

ANGLES = np.arange(-180,181,1)
ROLLS = tuple(range(-180,181,5))


def save(name,image):
    path = RESULTS/'assets'/f'{name}.jpg'
    assert not path.exists()
    assert cv2.imwrite(str(path),image,[cv2.IMWRITE_JPEG_QUALITY,94])
    return dict(file=f'assets/{path.name}',sha256=sha(path),size=list(image.shape[1::-1]))


def shoulder_metrics(ctx,state):
    v,j,local,world = state
    result = ctx.problem.measure(state,ctx.surface.hits(v),False)
    return dict(**result, arm_motion_mm=float(1000*(j[list(ARM_IDS)]-ctx.initial_j[list(ARM_IDS)]).norm(dim=1).max()),
                wrist_orientation_change_deg={s:float(np.rad2deg(np.linalg.norm(rv(q.T@world[w].numpy()))))
                      for (s,(_,_,w)),q in zip(CHAINS.items(),[ctx.state[3][20].numpy(),ctx.state[3][21].numpy()])})


def roll_state(ctx,l,r):
    twist = ctx.zeros[1].clone()
    twist[2:4] = as_t(np.deg2rad([l,r]))
    return ctx.mesh.model(ctx.zeros[0],twist)


def align_hinge(ctx):
    _,j,_,w = ctx.state
    out = []
    for i,(_, (s,e,_)) in enumerate(CHAINS.items()):
        axis = unit((j[e]-j[s]).numpy())
        h = w[s].numpy()@ctx.hinge.basis[i,:,2].numpy()*float(ctx.hinge.sign[i,0])
        n = ctx.hinge.normal[i].numpy()
        a,b = [v-axis*(v@axis) for v in (h,n)]
        out.append(float(np.rad2deg(np.arctan2(axis@np.cross(a,b),a@b))))
    return out


def axial(ctx):
    baseline = shoulder_metrics(ctx,ctx.state)
    candidates, sweeps = {},{}
    caps = ctx.cfg['absolute_pose_caps_deg']
    aligned = align_hinge(ctx)
    for i,(side,chain) in enumerate(CHAINS.items()):
        tag = 'L' if i==0 else 'R'
        values = sorted(set(ROLLS + (round(aligned[i],6),)))
        rows = []
        for a in values:
            lr = [0.,0.]
            lr[i] = a
            state = roll_state(ctx,*lr)
            data = shoulder_metrics(ctx,state)
            s,e,_ = chain
            magnitude = np.rad2deg(np.linalg.norm(rv(state[2][[s,e]].numpy()),axis=1))
            legal = bool(magnitude[0]<=caps[f'{tag}_Shoulder']+1e-4 and magnitude[1]<=caps[f'{tag}_Elbow']+1e-4)
            rows.append(dict(deg=a,dv3_loss=data['terms']['dv3'], shoulder=data['shoulder'][side],
                              elbow=data['elbow'][side],arm_motion_mm=data['arm_motion_mm'],
                              wrist_orientation_change_deg=data['wrist_orientation_change_deg'][side],caps_ok=legal))
        sweeps[side] = rows
    named = {'Adam original':(0.,0.),'Axial -60 deg':(-60.,-60.),'Axial +60 deg':(60.,60.),
             'Align elbow plane':aligned}
    images = {}
    for key,lr in named.items():
        state = roll_state(ctx,*lr)
        images[key] = (state[0].numpy(),state[1].numpy())
        candidates[key] = dict(roll_deg=list(lr),**shoulder_metrics(ctx,state))
    maximum = max(s['arm_motion_mm'] for b in sweeps.values() for s in b)
    max_wrist = max(s['wrist_orientation_change_deg'] for b in sweeps.values() for s in b)
    assert maximum < 1e-5 and max_wrist < 1e-4
    return dict(baseline=baseline,rolls_by_side=sweeps,named=candidates,max_center_delta_mm=maximum,
                max_wrist_angle_delta_deg=max_wrist),images


def swivel(ctx):
    initial = ctx.initial_j.numpy()
    world = ctx.state[3].numpy()
    results = {}
    for i,(side,(s,e,w)) in enumerate(CHAINS.items()):
        S,E,W = initial[[s,e,w]]
        axis = unit(W-S)
        moves = Rotation.from_rotvec(axis*np.deg2rad(ANGLES)[:,None]).apply(E-S)+S
        # Match the actual D v3 minimal-rotation transport for its swivel candidates.
        step = turns(E-S,moves-S)
        next_s = step@world[s]
        next_e = turns(step@(W-E),W-moves)@step@world[e]
        matrices = [world[ctx.parents[s]].T@next_s,next_s.transpose(0,2,1)@next_e]
        aa = [np.rad2deg(np.linalg.norm(rv(m),axis=1)) for m in matrices]
        tags = ['L','R'][i]
        caps = ctx.cfg['absolute_pose_caps_deg']
        allowed = (aa[0]<=caps[f'{tags}_Shoulder']) & (aa[1]<=caps[f'{tags}_Elbow'])
        pixels = np.stack([project(c,t,moves) for c,t in zip(ctx.cameras,ctx.transforms)],axis=1)
        distances = np.linalg.norm(pixels-ctx.xy[e],axis=-1)
        rmse = np.sqrt((distances**2).mean(1))
        best = int(np.argmin(np.where(allowed,rmse,np.inf)))
        results[side] = dict(stock_samples=[dict(angle_deg=int(a),rmse_px=float(rmse[int(180+a)]),
                        caps_ok=bool(allowed[int(180+a)]),errors_px=distances[int(180+a)].tolist())
                        for a in (-90,-30,0,30,90,180)],
                        best=dict(angle_deg=int(ANGLES[best]),rmse_px=float(rmse[best]),
                                  error_px_by_eye=distances[best].tolist(),
                                  elbow_change_mm=float(1000*np.linalg.norm(moves[best]-E))),
                        ranges=dict(sweep_degrees=ANGLES.tolist(),rmse_px=rmse.tolist(),caps_ok=allowed.tolist()),
                        shoulder_and_wrist_fixed=True)
    return results


def blend_shapes(ctx):
    initial = ctx.state
    original = ctx.mesh.correctives
    ctx.mesh.correctives = torch.zeros_like(original)
    try:
        variant = ctx.mesh.model(*ctx.zeros)
    finally:
        ctx.mesh.correctives = original
    assert torch.equal(variant[1],initial[1]) and torch.equal(variant[3],initial[3])
    stat = shoulder_metrics(ctx,variant)
    displayed = {'Standard SMPL-X':(initial[0].numpy(),initial[1].numpy()),
                 'Pose correctives removed':(variant[0].numpy(),variant[1].numpy())}
    delta = (variant[0]-initial[0]).norm(dim=1)
    return dict(no_pose_correctives=stat, max_vertex_shift_mm=float(1000*delta.max())),displayed


def render_states(ctx,states,annotated=True):
    rows = []
    for angle in (25.,-55.):
        view = ctx.root@mat([0.,np.deg2rad(angle),0.])
        center,scale = framing(states.values(),view)
        rows.append(np.hstack([panel(state,ctx.faces,view,center,scale,k,annotated) for k,state in states.items()]))
    return np.vstack(rows)


def detect_geometry(ctx):
    records = {}
    for k,name in ctx.names.items():
        out = triangulate(ctx.xy[k],ctx.cameras,ctx.transforms)
        assert out is not None
        p,meta = out
        xyz = ctx.initial_j[k].numpy()
        fit = [float(np.linalg.norm(project(c,t,xyz[None])[0]-uv))
               for c,t,uv in zip(ctx.cameras,ctx.transforms,ctx.xy[k])]
        records[name] = dict(**meta,dv3_reprojection_px=fit,dv3_minus_triangulated_mm=float(1000*np.linalg.norm(xyz-p)))
    example = read(RESULTS/'evidence/frames.json')
    aim = example['frames'][example['zero_offset']]
    checked = ctx.calibration['board_right_epipolar_mean_px_direct_transposed']
    idx = int(ctx.calibration['stretch_transposed'])
    return dict(joints=records,clock_difference_ms=aim['sync_ms'],
                native_roundtrip_max_px=ctx.calibration['native_grid_max_roundtrip_px'],
                calibration_board_avg_right_px=float(np.mean([p[idx] for p in checked.values()])))


def main():
    cv2.setNumThreads(1)
    ctx = Context()
    data, candidates = axial(ctx)
    blends, alternatives = blend_shapes(ctx)
    images = {'rolls':save('fixed_centres_rolls',render_states(ctx,candidates)),
              'blend':save('fixed_rotations_skin_response',render_states(ctx,alternatives,False))}
    inputs = detect_geometry(ctx)
    old_stat = read(RUN.parent/'2026-12-01_dv3_neutral_obj/evidence/results.json')
    assert sum(v['count'] for v in data['baseline']['shoulder'].values())==old_stat['shoulder_intersection_pairs']['dv3']
    write(RESULTS/'evidence/diagnosis.json',dict(frame=KEY,observations=inputs,swivel=swivel(ctx),axis_roll=data,
         skin_response=blends,assets=images, arm_body_inputs=ctx.inputs,
         calibration_sha256=[sha(p) for p in ctx.paths],exit_status=0))
    print('Verified both rotation mechanisms, projected detections and fixed-pose skin response',flush=True)


if __name__=='__main__':
    main()
