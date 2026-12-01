"""Test whether relative new folds and absolute folds give the same answer on pair 09."""
import numpy as np
import cv2
import torch
from early_init import OUT,body_reference,gate,src,read,write,sha
from measure_early_arm import panel
from fit_arms import ShoulderSurface,proj,as_t,mat,SLACK,SHAPE_SLACK
from geometry_terms import cone


def main():
    torch.set_num_threads(1)
    cases,_=gate.inputs()
    key='v004_09'
    case=cases[key]
    model,_=src.v3.ref.common.setup_model()
    layer=model.layer['neutral'].eval()
    faces=np.asarray(model.face,np.int32)
    parts=proj.groups(layer,faces)
    template=layer.v_template.detach().numpy()
    rest=(layer.J_regressor@layer.v_template).detach().numpy().astype(float)
    original,pack=case['body'],case['pack']
    orig_v,orig_j=src.mesh(layer,original,pack)
    surface=ShoulderSurface(faces,parts,template,rest,orig_v)
    data=read(OUT/'evaluation.json')['cases'][key]['metrics']
    ref=data['original']
    options=[]
    for name,x in data.items():
        if not name.startswith('hinge_'):
            continue
        if any(x['pixels'][k]>ref['pixels'][k]+v for k,v in SLACK.items()):
            continue
        if any(s[k]>ref['sides'][side][k]+slack for side,s in x['sides'].items()
               for k,slack in SHAPE_SLACK.items() if k!='new_sharp_edges'):
            continue
        options.append(name)
    alt=min(options,key=lambda n:(data[n]['sharp'],data[n]['plane']))
    _,seed,step=alt.split('_')
    alternate=original.copy()
    alternate[:23]=np.load(OUT/'checkpoints.npz')[step][8+10*(3+int(seed))]
    configs={'D v3':original,'Selected':np.load(OUT/(key+'_verified.npy')),'Lower plane error':alternate}
    stats,states={},{}
    for label,pose in configs.items():
        v,j=src.mesh(layer,pose,pack)
        states[label]=(v,j)
        _,angle=surface.edge_values(as_t(v))
        stats[label]={}
        for side,side_id in [('left',0),('right',1)]:
            a=angle[surface.edge_sides==side_id]
            stats[label][side]=dict(over45=int((a>45).sum()),over60=int((a>60).sum()),max_deg=float(a.max()),
                                      p95_deg=float(torch.quantile(a,.95)))
    root=mat(original[21])@mat(pack['global0'])
    photos=[]
    for a in (20,-40):
        view=root@mat([0,np.deg2rad(a),0])
        center=(orig_j[[16,17]].mean(0)+[0,0,0])@view
        photos.append(np.hstack([panel(state,faces,view,center,950,label,False) for label,state in states.items()]))
    target=OUT/'v004_09_shoulders.jpg'
    assert cv2.imwrite(str(target),np.vstack(photos))
    path=OUT/'v004_09_alternative.obj'
    cone.KEY=key
    cone.save_obj(path,states['Lower plane error'][0],faces)
    write(OUT/'ninth.json', dict(alternate=alt,alternate_metrics=data[alt],absolute_fold=stats,
           image_sha256=sha(target),alternative_obj_sha256=sha(path),exit_status=0))


if __name__=='__main__':
    main()
