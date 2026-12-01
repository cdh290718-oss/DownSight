"""Evaluate archived D v3 and equal-budget restarts using full SMPL-X surfaces."""
import numpy as np
import torch
from early_init import OUT, SEEDS, MODES, CHECKPOINTS, body_reference, gate, src, Hinge, read, sha, write, load_baseline
from fit_arms import Problem, ArmMesh, ShoulderSurface, proj, SIDES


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


def main():
    torch.set_num_threads(1)
    cases,_ = gate.inputs()
    rows,cfg,_ = load_baseline()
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
        for mode_i,mode in enumerate(MODES):
            for j in range(len(SEEDS)):
                for step in CHECKPOINTS:
                    pose = original.copy()
                    pose[:23] = checkpoints[str(step)][i+len(rows)*(mode_i*len(SEEDS)+j)]
                    metrics[f'{mode}_{j}_{step}'] = pooled(evaluate(pose),hinge.observations)
        results[key] = dict(metrics=metrics,observations=hinge.observations)
        print(key,flush=True)
    write(OUT/'evaluation.json',dict(cases=results,fit=fit,exit_status=0))


if __name__=='__main__':
    main()
