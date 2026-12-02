"""Golden D v9h post-selection. The caller supplies the v8h rig and camera bindings."""
from heapq import merge
from itertools import product

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from geometry_terms import Hinge, ShoulderSurface, elbow_model, as_t
from fit_arms import Problem, prior, proj, full_counts, SHAPE_SLACK, ArmMesh

SIDES = ('left','right')
COUNTS = ('arm_trunk', 'count', 'deep_count', 'deep_contact_area_mm2', 'absolute_over60')
ZERO = torch.zeros((6, 3), dtype=torch.float64)


def surface_metrics(surface, v):
    v = as_t(v)
    hits = surface.hits(v)
    rows = surface.measure(v, hits)
    _, angles = surface.edge_values(v)
    for i, side in enumerate(SIDES):
        for degree in (45, 60):
            rows[side]['absolute_over'+str(degree)] = int((angles[surface.edge_sides==i]>degree).sum())
    return rows


def acceptable(row, base, flagged=True):
    return (all(row[k] <= base[k] for k in COUNTS)
            and (not flagged or (row['arm_trunk'] < base['arm_trunk']
                                 and row['absolute_over60'] < base['absolute_over60']))
            and all(row[k] <= base[k]+slack for k,slack in SHAPE_SLACK.items() if k!='new_sharp_edges'))


def select(choice, v8h_pose, *, case, matched_hands, model, camera_type, cameras, cfg, mesh, attach):
    """Return (final_pose, receipt) given a completed v8h frame; None denotes v8h fallback."""
    if choice is not None:
        return v8h_pose, dict(status='v8h_selected', choice=choice)
    body, pack = case['body'], case['pack']
    hand = v8h_pose
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face,np.int32)
    labels = proj.groups(layer,faces)
    rest = (layer.J_regressor @ layer.v_template).numpy().astype(float)
    vb, _ = mesh(body)
    vh, jh = mesh(hand)
    surface = ShoulderSurface(faces,labels,layer.v_template.numpy(),rest,vb)
    hinge = Hinge(rest,case['row']['points'],cameras,case['views'])
    problem = Problem(case,pack,model,camera_type,cfg,None,surface,hinge,True)

    def evaluate(pose):
        state = ArmMesh(layer,pose,pack,{}).model(ZERO,ZERO[:,0])
        data = problem.measure(state,surface.hits(state[0]),True)
        data['shoulder'] = surface_metrics(surface,state[0].numpy())
        return data

    base = {'body':evaluate(body),'hand':evaluate(hand)}
    whole = full_counts(vh,faces,labels)
    candidates = [[],[]]
    audit = {}
    for n, side in enumerate(SIDES):
        b = base['body']['shoulder'][side]
        h = base['hand']['shoulder'][side]
        flagged = h['arm_trunk']>0 and h['deep_count']>0 and h['absolute_over60']>0
        audit[side] = dict(flagged=flagged)
        if not flagged:
            candidates[n].append((0,0,0,0,body.copy()))
            continue
        s,e,w = elbow_model.CHAINS[n]
        frame = elbow_model.Elbow(rest,n)
        ms,me,mw = Rotation.from_rotvec(hand[[s-1,e-1,w-1]]).as_matrix()
        c = 13+n
        clav_axis = elbow_model.unit(rest[s]-rest[c])
        mc = Rotation.from_rotvec(body[c-1]).as_matrix()
        for step in (10,5):
            if candidates[n]:
                break
            audit[side]['grid_step_deg'] = step
            for t in range(-60,61,step):
                clav = Rotation.from_rotvec(np.deg2rad(t)*clav_axis).as_matrix()
                collar = Rotation.from_matrix(mc@clav)
                if np.rad2deg(collar.magnitude())>problem.arm_caps[n]+.02:
                    continue
                for a in range(-180,180,step):
                    if abs(a)>145:
                        continue
                    upper = Rotation.from_rotvec(np.deg2rad(a)*frame.upper).as_matrix()
                    shoulder = Rotation.from_matrix(clav.T@ms@upper)
                    if np.rad2deg(shoulder.magnitude())>problem.arm_caps[2+n]+.02:
                        continue
                    for f in range(-100,101,step):
                        if step<10 and t%10==0 and a%10==0 and f%10==0:
                            continue
                        fore = Rotation.from_rotvec(np.deg2rad(f)*frame.distal).as_matrix()
                        elbow = Rotation.from_matrix(upper.T@me@fore)
                        wrist = Rotation.from_matrix(fore.T@mw)
                        if not elbow_model.legal(frame.decompose(elbow.as_matrix())):
                            continue
                        if np.rad2deg(elbow.magnitude())>problem.arm_caps[4+n]+.02 or (side in matched_hands and np.rad2deg(wrist.magnitude())>100):
                            continue
                        trial = body.copy()
                        trial[[c-1,s-1,e-1]] = [collar.as_rotvec(),shoulder.as_rotvec(),elbow.as_rotvec()]
                        metrics = surface_metrics(surface,mesh(trial)[0])[side]
                        if not acceptable(metrics,b):
                            continue
                        attached = attach(trial)
                        out = surface_metrics(surface,mesh(attached)[0])[side]
                        if not acceptable(out,h) or np.rad2deg(np.linalg.norm(attached[w-1]))>100.01:
                            continue
                        score = sum(out[k]/max(h[k],1) for k in ('arm_trunk','absolute_over60','deep_contact_area_mm2'))
                        candidates[n].append((score,t,a,f,trial))
        candidates[n].sort(key=lambda t:t[:3])
    selected = None
    combined = 0
    flagged = any(info['flagged'] for info in audit.values())
    ranked = merge(*(product([left], candidates[1]) for left in candidates[0]),
                   key=lambda pair: pair[0][0]+pair[1][0]) if flagged else ()
    for left,right in ranked:
        trial = body.copy()
        for n, entry in enumerate((left,right)):
            idx = [12+n,15+n,17+n]
            trial[idx] = entry[4][idx]
        attached = attach(trial)
        v,j = mesh(attached)
        before,after = evaluate(trial),evaluate(attached)
        combined += 1
        if not before['feasible'] or not after['feasible']:
            continue
        if any(not acceptable(stage['shoulder'][s],base[k]['shoulder'][s],audit[s]['flagged'])
               for k,stage in [('body',before),('hand',after)] for s in SIDES):
            continue
        if any(after['elbow'][s]['hinge_to_stereo_plane_deg'] is not None and
               after['elbow'][s]['hinge_to_stereo_plane_deg']>base['hand']['elbow'][s]['hinge_to_stereo_plane_deg']+3 for s in SIDES):
            continue
        vi = full_counts(v,faces,labels)
        if any(vi[k]>whole[k] for k in vi):
            continue
        selected = dict(body=before,hand=after,whole=vi,axial_deg=[left[1:4],right[1:4]])
        break

    receipt = dict(status='unresolved' if flagged else 'screen_pass', audit=audit,
                   combinations_checked=combined, whole_v8h=whole)
    if selected is None:
        return hand, receipt
    receipt.update(status='repaired', coarse=selected)
    pose, refinement = refine(trial, attached, selected, base, audit, rest, problem, hinge,
                              surface, mesh, faces, labels, matched_hands, evaluate)
    if refinement is not None:
        receipt.update(status='refined', fine=refinement)
    v,j = mesh(pose)
    delta = float(1000*np.max(np.linalg.norm(j[:22]-jh[:22],axis=1)))
    worlds = [prior.fk(p,pack,rest,layer.parents.numpy())[1] for p in (hand,pose)]
    palm = {s:prior.angle(worlds[1][20+i]@worlds[0][20+i].T) for i,s in enumerate(SIDES) if s in matched_hands}
    for i,s in enumerate(SIDES):
        if s not in matched_hands and not np.array_equal(pose[19+i],hand[19+i]):
            raise ValueError('unmatched wrist changed')
    final = (refinement or selected)['hand']
    pixel_delta = max(abs(final['pixels'][k]-base['hand']['pixels'][k])
                      for k in ('body_px','shoulder_px','elbow_px','wrist_px'))
    if delta>=.01 or max(palm.values(),default=0.)>=.001 or pixel_delta>=.01 or not np.array_equal(pose[23:],hand[23:]):
        raise ValueError('joint, pixel or hand invariant failed')
    receipt.update(max_joint_delta_mm=delta, matched_palm_delta_deg=palm, max_pixel_delta=pixel_delta)
    return pose,receipt


def refine(body, hand, coarse, original, audit, rest, problem, hinge, surface, mesh, faces, labels, matched_hands, detail):
    eligible = [i for i,s in enumerate(SIDES) if audit[s]['flagged']]
    n = max(eligible,key=lambda i:coarse['hand']['shoulder'][SIDES[i]]['arm_trunk'])
    base = coarse
    surf = surface
    side = SIDES[n]
    s,e,w = elbow_model.CHAINS[n]
    c = 13+n
    frame = elbow_model.Elbow(rest,n)
    axis = elbow_model.unit(rest[s]-rest[c])
    rc,rs,re,rw = Rotation.from_rotvec(hand[[c-1,s-1,e-1,w-1]]).as_matrix()
    pool = []
    initial = np.array(coarse['axial_deg'][n])
    for steps in sorted(set(product(range(-10,11,2),repeat=3)) | set(product(range(-4,5),repeat=3))):
        if (np.abs(initial+steps)>[60,145,100]).any():
            continue
        ca,ua,fa = [Rotation.from_rotvec(np.deg2rad(v)*axis0).as_matrix() for v,axis0 in zip(steps,(axis,frame.upper,frame.distal))]
        rots = [rc@ca,ca.T@rs@ua,ua.T@re@fa,fa.T@rw]
        angles = np.rad2deg(Rotation.from_matrix(rots).magnitude())
        if (angles > [problem.arm_caps[n].item()+.02,problem.arm_caps[2+n].item()+.02,problem.arm_caps[4+n].item()+.02,np.rad2deg(np.linalg.norm(hand[w-1]))+.001 if side in matched_hands else float('inf')]).any() or not elbow_model.legal(frame.decompose(rots[2])):
            continue
        trial = body.copy()
        trial[[c-1,s-1,e-1]] = Rotation.from_matrix(rots[:3]).as_rotvec()
        post = hand.copy()
        post[:19] = trial[:19]
        if side in matched_hands:
            post[w-1] = Rotation.from_matrix(rots[3]).as_rotvec()
        after = surface_metrics(surf,mesh(post)[0])
        if after[side]['arm_trunk']>=base['hand']['shoulder'][side]['arm_trunk']:
            continue
        # Preserve the original repair's before/after requirements against the original fallback.
        if not all(acceptable(after[arm],original['hand']['shoulder'][arm],audit[arm]['flagged']) for arm in SIDES):
            continue
        # Compare visible final shoulder outcomes against the previously delivered repair.
        if any(after[arm][m]>base['hand']['shoulder'][arm][m]+.001 for arm in SIDES
               for m in ('arm_trunk','absolute_over60','deep_contact_area_mm2','deep_count')):
            continue
        before = surface_metrics(surf,mesh(trial)[0])
        if not all(acceptable(before[arm],original['body']['shoulder'][arm],audit[arm]['flagged']) for arm in SIDES):
            continue
        pre, final = detail(trial),detail(post)
        if not pre['feasible'] or not final['feasible']:
            continue
        if final['elbow'][side]['hinge_to_stereo_plane_deg'] is not None and final['elbow'][side]['hinge_to_stereo_plane_deg']>base['hand']['elbow'][side]['hinge_to_stereo_plane_deg']+3:
            continue
        tie = 0.
        for record in (pre,final):
            values = [(record['elbow'][s]['hinge_to_stereo_plane_deg'],obs['weight'])
                      for s,obs in zip(SIDES,hinge.observations) if obs['weight']>0]
            plane = 0.
            if values:
                errors,weights = zip(*values)
                plane = np.average(errors,weights=weights)
            tie += sum(row['new_sharp_edges'] for row in record['shoulder'].values())+.3*plane
        wrists = [np.rad2deg(np.linalg.norm(post[19+i])) for i,s in enumerate(SIDES) if s in matched_hands]
        pool.append((float(np.mean(wrists)) if wrists else 0.,float(tie),steps,post,pre,final))
    for wrist,tie,steps,pose,pre,final in sorted(pool,key=lambda x:x[:3]):
        whole = full_counts(mesh(pose)[0],faces,labels)
        if all(v<=coarse['whole'][k] for k,v in whole.items()):
            return pose,dict(steps_deg=steps,side=side,mean_wrist_deg=wrist,whole=whole,body=pre,hand=final)
    return hand,None
