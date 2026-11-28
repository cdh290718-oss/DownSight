"""v3 joint search with the model shoulder midpoint as the trunk rotation pivot."""
import numpy as np
import torch
from anchor24 import ShoulderProblem
from search import CHAINS, FIELDS, chain_options, rot, rv, unit


def frame(item, wrist, baseline, model, camera, cfg):
    p = ShoulderProblem([dict(item,condition='baseline')],cfg,model,camera)
    seed = torch.from_numpy(wrist['global0']).float().reshape(1,3)
    assert not wrist['betas'].any() and not any(pt['accepted'] for pt in item['points'])
    caps = dict(zip(p.body_ids.tolist(),p.caps.numpy()))
    def evaluate(body, delta, tr):
        b = torch.as_tensor(np.asarray(body),dtype=torch.float32)
        n = len(b)
        d,t = [torch.as_tensor(np.asarray(v),dtype=torch.float32).expand(n,3) for v in [delta,tr]]
        beta = torch.zeros(n,10)
        xyz,rh = p.fk(b,beta,seed.expand(n,3),d,t)
        p.bodyvar = b[:,p.body_ids]
        loss,ok,_ = p.objective((xyz,rh,beta))
        assert torch.isfinite(loss).all()
        return xyz.numpy(),loss.numpy(),ok.numpy()

    body,delta,tr = [wrist[k] for k in FIELDS[:3]]
    xyz,old_loss,ok = evaluate([body],delta,tr)
    assert ok[0]
    start = xyz[0].astype(float)
    pts = {pt['native_index']:pt for pt in item['points']}
    rays = {}
    for _,e,w in CHAINS:
        if all(pts[e]['valid']) and all(pts[w]['valid']):
            pix = np.asarray(pts[w]['xy'][:1])
            rays[w] = [unit(start[w]),unit(p.cameras[0].camera2world_ray(pix)[0])]
    seeds = [('fixed',body,delta)]
    for axis in np.eye(3):
        for angle in [-4,4]:
            step = rot(axis*np.deg2rad(angle))
            tag = str(int(axis.argmax()))+'_'+str(angle)
            seeds.append(('root_'+tag,body,rv(step@rot(delta))))
            spine = body.copy()
            spine[8] = rv(rot(body[8])@step)
            if np.linalg.norm(spine[8]) <= caps[8]:
                seeds.append(('spine3_'+tag,spine,delta))

    output = []
    trials = 0
    base_loss = float(evaluate([baseline['body_pose']],baseline['delta'],baseline['translation'])[1][0])
    def keep(name,pose,d,t,loss):
        return dict(name=name,body_pose=pose,delta=d,translation=t,loss=float(loss))
    output.extend([keep('baseline',baseline['body_pose'],baseline['delta'],baseline['translation'],base_loss),
                   keep('wrist',body,delta,tr,old_loss[0])])
    for tag,pose,d in seeds:
        xyz = evaluate([pose],d,tr)[0][0].astype(float)
        t = tr + (start[[16,17]] - xyz[[16,17]]).mean(axis=0)
        xyz,loss,ok = evaluate([pose],d,t)
        if not ok[0]:
            continue
        joint = xyz[0].astype(float)
        assert np.linalg.norm((joint[[16,17]] - start[[16,17]]).mean(axis=0))<2e-6
        parents = p.fk.parents
        world = [rot(d)@rot(wrist['global0'])]
        for k in range(1,22):
            world.append(world[parents[k]]@rot(pose[k-1]))
        banks, mids, ends = [],[],[]
        for s,e,w in CHAINS:
            local,mid,end = [],[],[]
            if w in rays:
                local,mid,end = chain_options(joint,world,parents,(s,e,w),rays[w],np.linalg.norm(start[w]),
                                              [caps[s-1],caps[e-1]])
            bank = np.repeat(pose[None],1+len(local),axis=0)
            if len(local):
                bank[1:,[s-1,e-1]] = local
            banks.append(bank)
            mids.append(np.vstack([joint[e],np.asarray(mid).reshape(-1,3)]))
            ends.append(np.vstack([joint[w],np.asarray(end).reshape(-1,3)]))
        xyz,loss,valid = evaluate(np.concatenate(banks),d,t)
        trials += len(loss)
        merged = pose.copy()
        offset = 0
        for (s,e,w),bank,mid,end in zip(CHAINS,banks,mids,ends):
            sl = slice(offset,offset+len(bank))
            err = max(np.linalg.norm(xyz[sl,e]-mid,axis=1).max(),np.linalg.norm(xyz[sl,w]-end,axis=1).max())
            assert err < 5e-5, (item['pair'],tag,w,err)
            assert valid[offset]
            j = np.where(valid[sl],loss[sl],np.inf).argmin()
            merged[[s-1,e-1]] = bank[j,[s-1,e-1]]
            offset += len(bank)
        _,combined,good = evaluate([merged],d,t)
        assert good[0]
        output.append(keep(tag,merged,d,t,combined[0]))
    assert output[2]['name']=='fixed'
    return output,trials
