"""Check the geometry trade-off over one full axial turn for the most affected wrist."""

import numpy as np
import torch

import repair as q


def main():
    torch.set_num_threads(1)
    w=q.read(q.ARCHIVE/'chest_evidence.json')
    with np.load(q.WORK/'smoothing_20261209/verified_poses.npz',allow_pickle=False) as z:
        p,g,b,d,ids=[z[k] for k in ('pose','global0','betas','heading_delta','frames')]
    t=np.asarray(w['timing_ticks'])/60000
    model,_=q.src.v3.ref.common.setup_model()
    l=model.layer['neutral'].eval()
    f=np.asarray(model.face,np.int32)
    v=l.v_template.numpy()
    j=(l.J_regressor@l.v_template).numpy()
    parent=l.parents.numpy()
    weights=l.lbs_weights.numpy()
    patches=np.asarray(q.read(q.floor.PATCHES)['neutral_sole_vertex_patches'])
    _,_,_,_,_,track,root,*_=q.presentation_track(l,p,q.ref.model_rot(p[:,21])@q.ref.model_rot(g),
        q.ref.model_rot(d)@q.ref.model_rot(g),b[0],t,patches,j,parent)
    axes=[q.torso.unit(j[20+i]-j[18+i]) for i in range(2)]
    e=[[q.loops.section(v,f,j[18+i],axis,a) for a in q.ELBOW_OFFSETS] for i,axis in enumerate(axes)]
    w=[[q.loops.section(v,f,j[20+i],axis,a) for a in q.WRIST_OFFSETS] for i,axis in enumerate(axes)]
    forearms=[f[weights[f][:,:,[18+i,20+i]].sum(axis=2).mean(axis=1)>=.65] for i in range(2)]
    arms=np.column_stack([weights[f][:,:,ids].sum(axis=2).mean(axis=1)>.25
                            for ids in [[16+i,18+i,20+i,*range(25+15*i,40+15*i)] for i in range(2)]])
    k=int(np.flatnonzero(ids==162)[0])
    pose=track[k]
    pack=dict(global0=q.ref.rotvec(root[k]),betas=b[0])
    mesh,J=q.src.mesh(l,pose,pack)
    base=q.widths(mesh,J,forearms,e,w)[0]
    counts=q.crossing_counts(mesh,f,arms)
    standard=pose.copy()
    standard[19:21]=0
    vw,jw=q.src.mesh(l,standard,pack)
    wref=q.wrist_width(vw,jw,forearms)[0]
    standard[17:19]=0
    ve,_=q.src.mesh(l,standard,pack)
    eref=q.materials(ve,e[0])
    wring=q.materials(ve,w[0])
    result=[]
    for z in np.arange(-180.,181.,5.):
        vv,jj=q.src.mesh(l,q.transfer(pose,0,axes[0],z),pack)
        m=q.widths(vv,jj,forearms,e,w)[0]
        n=q.crossing_counts(vv,f,arms)
        result.append(dict(transfer_deg=z,widths_mm=m.tolist(),collisions=n.tolist(),
           elbow_pass=bool(np.all(m[1:4]>=np.minimum(base[1:4],.91*eref)-.25)),
           wrist_pass=bool(np.all(m[4:]>=np.minimum(base[4:],.80*wring)-.5)),
           intersection_pass=bool(np.all(n<=counts))))
    report=dict(frame=int(ids[k]),s=float(t[k]),reference_wrist_width_mm=wref,baseline_mm=base.tolist(),
          baseline_collisions=counts.tolist(),full_roll_probe=result)
    q.write(q.OUT.parent/'probe_frame162.json',report)



if __name__ == '__main__':
    main()
