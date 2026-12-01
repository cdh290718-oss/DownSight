"""Transfer the early upper-arm direction to D v3 by compensated collar and shoulder rolls."""
import sys
import numpy as np
import torch
from early_init import RUN,OUT,MODES,SEEDS,body_reference,gate,src,Hinge,read,write,sha
from measure_early_arm import pooled,render
from polish import eligible,score
from fit_arms import Problem,ArmMesh,ShoulderSurface,proj,prior,SIDES,mat,full_counts
from geometry_terms import cone


def main(indices):
    torch.set_num_threads(1)
    cases,_ = gate.inputs()
    rows,_,cfg,_ = body_reference.load_baseline()
    body_reference.prev.base.fit.camera_files = gate.cameras
    model,Camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face,np.int32)
    parts = proj.groups(layer,faces)
    template=layer.v_template.detach().numpy()
    rest=(layer.J_regressor@layer.v_template).detach().numpy().astype(float)
    cameras = [Camera(p) for p in gate.cameras()]
    early = read(OUT/'evaluation.json')['cases']
    checkpoints = dict(np.load(OUT/'checkpoints.npz'))
    for i in indices:
        row=rows[i]
        key=row['pair']
        case=cases[key]
        orig,pack=case['body'],case['pack']
        surface=ShoulderSurface(faces,parts,template,rest,src.mesh(layer,orig,pack)[0])
        hinge=Hinge(rest,row['points'],cameras,case['views'])
        mesh=ArmMesh(layer,orig,pack,{})
        problem=Problem(case,pack,model,Camera,cfg,mesh,surface,hinge,True)
        zero=torch.zeros((6,3),dtype=torch.float64)
        def measure(twist):
            state=mesh.model(zero,torch.tensor(np.deg2rad(twist),dtype=torch.float64))
            return state,problem.measure(state,surface.hits(state[0]),True)
        initial,ref=measure(np.zeros(6))
        states={'D v3':src.mesh(layer,orig,pack)}
        result={}
        picked=read(OUT/(key+'_polish.json'))
        for mode in MODES:
            name=early[key]['raw'][mode]
            _,j,step=name.split('_')
            source=orig.copy()
            source[:23]=checkpoints[step][i+len(rows)*(MODES.index(mode)*len(SEEDS)+int(j))]
            _,world=prior.fk(source,pack,rest,layer.parents.numpy())
            twist=np.zeros(6)
            trace=[]
            for side,(shoulder,elbow) in enumerate(((16,18),(17,19))):
                if hinge.observations[side]['weight']<=0:
                    continue
                axis=(initial[1][elbow]-initial[1][shoulder]).numpy()
                axis/=np.linalg.norm(axis)
                h=hinge.basis[side,:,2].numpy()
                a=initial[3][shoulder].numpy()@h
                b=world[shoulder]@h
                a,b=[v-axis*(v@axis) for v in (a,b)]
                goal=np.rad2deg(np.arctan2(axis@np.cross(a,b),a@b))
                best=score(pooled(measure(twist)[1],hinge.observations))
                best_twist=twist.copy()
                for fraction in (.08,.16,.28,.45,.7,1.):
                    for collar in (-32.,-16.,0.,16.,32.):
                        proposal=twist.copy()
                        proposal[side]=collar
                        proposal[2+side]=fraction*goal
                        st,data=measure(proposal)
                        allowed=eligible(data,ref)
                        summary=pooled(data,hinge.observations)
                        val=score(summary)
                        trace.append([side,round(fraction*goal,4),collar,allowed,val,summary['count'],summary['sharp']])
                        if allowed and val<best:
                            best,best_twist=val,proposal
                twist=best_twist
            state,data=measure(twist)
            summary=pooled(data,hinge.observations)
            assert eligible(data,ref)
            assert float((state[1]-initial[1]).abs().max())<1e-7
            earlier=picked['modes'][mode]
            use=score(summary)<score(earlier['metrics'])-1e-9
            selected=mesh.export(state[2]) if use else None
            result[mode]=dict(chosen='transferred roll' if use else earlier['chosen'],
                metrics=summary if use else earlier['metrics'],angles_deg=twist.tolist(),trace=trace)
            if mode=='hinge':
                if not use:
                    selected=np.load(OUT/(key+'_final.npy'))
                states['Selected']=src.mesh(layer,selected,pack)
                np.save(OUT/(key+'_verified.npy'),selected)
                cone.KEY=key
                path=OUT/(key+'_verified.obj')
                v=cone.save_obj(path,states['Selected'][0],faces)
                states['Selected']=v,states['Selected'][1]
                if key=='v004_09':
                    states['Early before filters']=src.mesh(layer,source,pack)
        img=render(key+'_verified',states,faces,mat(orig[21])@mat(pack['global0']))
        whole={k:full_counts(v,faces,parts) for k,(v,j) in states.items()}
        write(OUT/(key+'_transfer.json'),dict(key=key,modes=result,whole_mesh=whole,image_sha256=img,obj_sha256=sha(path),exit_status=0))
        print(key,result['hinge']['chosen'],result['hinge']['metrics']['plane'],flush=True)


if __name__=='__main__':
    main(list(map(int,sys.argv[1:])) or list(range(10)))
