"""Evaluate archived D v3 and equal-budget restarts using full SMPL-X surfaces."""
import sys
import cv2
import numpy as np
import torch
from early_init import RUN, OUT, SEEDS, MODES, CHECKPOINTS, body_reference, gate, src, Hinge, read, sha, write
from fit_arms import Problem, ArmMesh, ShoulderSurface, proj, as_t, acceptable, full_counts, SIDES, mat
sys.path.insert(0,str(RUN.parent/'2026-12-01_dv3_neutral_obj'))
from render_obj import panel, framing


def pooled(metrics,observations):
    sides = list(metrics['shoulder'].values())
    weights,angles = [],[]
    for i,s in enumerate(SIDES):
        angle = metrics['elbow'][s]['hinge_to_stereo_plane_deg']
        if angle is not None:
            weights.append(observations[i]['weight'])
            angles.append(angle)
    return dict(pixels=metrics['pixels'],count=sum(s['count'] for s in sides),
                deep=sum(s['deep_count'] for s in sides),sharp=sum(s['new_sharp_edges'] for s in sides),
                plane=float(np.average(angles,weights=weights)) if angles else None,
                weight=sum(weights), sides=metrics['shoulder'],elbow=metrics['elbow'])


def render(key,states,faces,root):
    columns = []
    for a in (25,-55):
        view = root@mat([0,np.deg2rad(a),0])
        center,scale = framing(states.values(),view)
        columns.append(np.hstack([panel(state,faces,view,center,scale,k,False) for k,state in states.items()]))
    dest = OUT/(key+'.jpg')
    assert cv2.imwrite(str(dest),np.vstack(columns))
    return sha(dest)


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cases,_ = gate.inputs()
    rows,_,cfg,_ = body_reference.load_baseline()
    body_reference.prev.base.fit.camera_files = gate.cameras
    model,Camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face,np.int32)
    parts = proj.groups(layer,faces)
    template = layer.v_template.detach().numpy()
    rest = (layer.J_regressor@layer.v_template).detach().numpy().astype(float)
    cameras = [Camera(p) for p in gate.cameras()]
    fit = read(OUT/'fit.json')
    assert sha(OUT/'checkpoints.npz')==fit['parameters_sha256']
    checkpoints = dict(np.load(OUT/'checkpoints.npz'))
    results = {}
    for i,row in enumerate(rows):
        key = row['pair']
        case = cases[key]
        pack,original = case['pack'],case['body']
        orig_v,_ = src.mesh(layer,original,pack)
        surface = ShoulderSurface(faces,parts,template,rest,orig_v)
        hinge = Hinge(rest,row['points'],cameras,case['views'])
        problem = Problem(case,pack,model,Camera,cfg,None,surface,hinge,True)
        def evaluate(pose):
            mesh = ArmMesh(layer,pose,pack,{})
            state = mesh.model(torch.zeros((6,3),dtype=torch.float64),torch.zeros(6,dtype=torch.float64))
            data = problem.measure(state,surface.hits(state[0]),True)
            return data
        reference = evaluate(original)
        base = pooled(reference,hinge.observations)
        metrics = {'original':base}
        poses = {'original':original}
        chosen,raw = {},{}
        for mode_i,mode in enumerate(MODES):
            choices = []
            for j,seed in enumerate(SEEDS):
                for step in CHECKPOINTS:
                    name = f'{mode}_{j}_{step}'
                    pose = original.copy()
                    pose[:23] = checkpoints[str(step)][i+len(rows)*(mode_i*len(SEEDS)+j)]
                    data = evaluate(pose)
                    summary = pooled(data,hinge.observations)
                    ok = acceptable(data,reference)
                    for side in SIDES:
                        s,b = summary['sides'][side],base['sides'][side]
                        ok = ok and s['deep_count']<=b['deep_count'] and s['count']<=b['count']
                        a0 = base['elbow'][side]['hinge_to_stereo_plane_deg']
                        if a0 is not None:
                            ok = ok and summary['elbow'][side]['hinge_to_stereo_plane_deg']<=a0+3
                    summary['eligible'] = bool(ok)
                    metrics[name] = summary
                    poses[name] = pose
                    choices.append(name)
            def order(name):
                v = metrics[name]
                return ((v['plane'] or 0) + .12*v['deep']+.5*v['sharp']+v['pixels']['body_px'])
            raw[mode] = min(choices,key=order)
            chosen[mode] = min(['original']+[n for n in choices if metrics[n]['eligible']],key=order)
        label = chosen['hinge']
        comparisons = {'D v3':original,'Equal budget':poses[chosen['control']],
                       'Early hinge':poses[label]}
        if raw['hinge']!=label:
            comparisons['Before filters']=poses[raw['hinge']]
        states = {n:src.mesh(layer,p,pack) for n,p in comparisons.items()}
        full = {n:full_counts(v,faces,parts) for n,(v,joints) in states.items()}
        pic = render(key,states,faces,mat(original[21])@mat(pack['global0']))
        np.save(OUT/(key+'_body.npy'),poses[label])
        results[key] = dict(metrics=metrics,selected=chosen,raw=raw,whole_mesh=full,
                            observations=hinge.observations,image_sha256=pic,selected_body_sha256=sha(OUT/(key+'_body.npy')))
        print(key,label,raw['hinge'],base['plane'],metrics[label]['plane'],metrics[raw['hinge']]['plane'],flush=True)
    write(OUT/'evaluation.json',dict(cases=results,fit=fit,exit_status=0))


if __name__=='__main__':
    main()
