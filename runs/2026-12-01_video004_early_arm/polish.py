"""Refine each early solution using the shoulder surface and original stereo observations."""
import sys
import numpy as np
import torch
from early_init import OUT, RUN, SEEDS, MODES, body_reference, gate, src, Hinge, read, write, sha
from measure_early_arm import pooled, render
from fit_arms import (Problem,ArmMesh,ShoulderSurface,proj,as_t,acceptable,full_counts,
                      SIDES,mat,matrix_angle,ARMS,prior)
from geometry_terms import cone

STEPS = 125


def eligible(data,ref):
    if not acceptable(data,ref):
        return False
    for s in SIDES:
        a,b = data['shoulder'][s],ref['shoulder'][s]
        if any(a[k]>b[k] for k in ('count','deep_count')):
            return False
        angle = ref['elbow'][s]['hinge_to_stereo_plane_deg']
        if angle is not None and data['elbow'][s]['hinge_to_stereo_plane_deg']>angle+3:
            return False
    return True


def score(v):
    return (v['plane'] or 0)+.12*v['deep']+.5*v['sharp']+v['pixels']['body_px']


def solve(problem,ref,mode):
    angle = torch.zeros(6,3,dtype=torch.float64,requires_grad=True)
    twist = torch.zeros(6,dtype=torch.float64,requires_grad=True)
    opt = torch.optim.Adam([angle,twist],lr=.007)
    records = []
    winners = []
    for step in range(STEPS+1):
        opt.zero_grad(set_to_none=True)
        state = problem.mesh.model(angle,twist)
        if step%3==0 or step%10==0 or step==STEPS:
            hits = problem.surface.hits(state[0])
        loss,_,_ = problem.objective(*state,hits,mode=='hinge')
        length,fold = problem.surface.edge_values(state[0])
        ratio = length/problem.surface.nominal
        reference_angle = problem.surface.reference_angle
        excess = torch.minimum((fold-42).relu(),(fold-reference_angle-18).relu())
        loss = loss + .006*((ratio-1).abs()/.45).pow(4).mean()+.008*(excess.topk(32).values/20).square().mean()
        caps = torch.rad2deg(matrix_angle(state[2][list(ARMS)]))
        loss = loss+.002*((caps-problem.arm_caps).relu()/3).square().sum()
        if step%10==0 or step==STEPS:
            d = problem.measure(state,hits,mode=='hinge')
            m = pooled(d,problem.hinge.observations)
            m['eligible'] = eligible(d,ref)
            records.append(dict(step=step,metrics=m))
            if m['eligible']:
                winners.append((score(m),problem.mesh.export(state[2]),m))
        if step==STEPS:
            break
        loss.backward()
        assert torch.isfinite(angle.grad).all() and torch.isfinite(twist.grad).all()
        opt.step()
    return records,winners


def main():
    torch.set_num_threads(1)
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
    checkpoints = dict(np.load(OUT/'checkpoints.npz'))
    early = read(OUT/'evaluation.json')['cases']
    for i in map(int,sys.argv[1:] or [8,*range(8),9]):
        row = rows[i]
        key = row['pair']
        case = cases[key]
        orig,pack = case['body'],case['pack']
        surf = ShoulderSurface(faces,parts,template,rest,src.mesh(layer,orig,pack)[0])
        hinge = Hinge(rest,row['points'],cameras,case['views'])
        def problem(pose):
            return Problem(case,pack,model,Camera,cfg,ArmMesh(layer,pose,pack,{}),surf,hinge,True)
        def measure(p):
            state = p.mesh.model(torch.zeros((6,3),dtype=torch.float64),torch.zeros(6,dtype=torch.float64))
            return p.measure(state,surf.hits(state[0]),True)
        def pose_from(name):
            pose = orig.copy()
            if name!='original':
                mode,j,step = name.split('_')
                pose[:23]=checkpoints[step][i+len(rows)*(MODES.index(mode)*len(SEEDS)+int(j))]
            return pose
        ref = measure(problem(orig))
        states = {'D v3':src.mesh(layer,orig,pack)}
        modes = {}
        for mode in MODES:
            unpolished = early[key]['selected'][mode]
            selected = pose_from(unpolished)
            summary = early[key]['metrics'][unpolished]
            best = score(summary)
            name = unpolished
            trials = {}
            raw = early[key]['raw'][mode]
            for start in dict.fromkeys([raw, f'{mode}_0_1800']):
                trace,winners = solve(problem(pose_from(start)),ref,mode)
                trials[start]=trace
                if winners:
                    rank,pose,m = min(winners,key=lambda w:w[0])
                    if rank<best:
                        name,best,selected,summary = start+' polished',rank,pose,m
            exported = measure(problem(selected))
            assert eligible(exported,ref)
            summary = pooled(exported,hinge.observations)
            states[mode] = src.mesh(layer,selected,pack)
            modes[mode] = dict(chosen=name, metrics=summary, trials=trials)
            if mode=='hinge':
                np.save(OUT/(key+'_final.npy'),selected)
        path = OUT/(key+'_final.obj')
        cone.KEY = key
        vertices = cone.save_obj(path,states["hinge"][0],faces)
        states["hinge"] = vertices,states["hinge"][1]
        if key=='v004_09' and modes['hinge']['chosen']=='original':
            states['Early before filters']=src.mesh(layer,pose_from(early[key]['raw']['hinge']),pack)
        pic = render(key+'_final',states,faces,mat(orig[21])@mat(pack['global0']))
        full={k:full_counts(v,faces,parts) for k,(v,j) in states.items()}
        write(OUT/(key+'_polish.json'),dict(key=key,modes=modes,whole_mesh=full,image_sha256=pic,obj_sha256=sha(path),exit_status=0))
        print(key,modes['hinge']['chosen'],modes['hinge']['metrics']['plane'],flush=True)


if __name__=='__main__':
    main()
