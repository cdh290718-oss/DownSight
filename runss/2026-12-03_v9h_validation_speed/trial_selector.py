"""CPU implementation of the frozen v9h search with exact rejection gates."""
from functools import lru_cache
from heapq import merge
from itertools import product
from time import monotonic

import numpy as np
import torch
from scipy.spatial.transform import Rotation
import v9h as ref
from inspect_obj import cuts
from geometry_terms import as_t, angle_between, mat
from fit_arms import HAND_LABELS

try:
    from collision_cpu import intersections
except ImportError:
    from geometry_terms import strict_intersections as intersections


class Surface(ref.ShoulderSurface):
    def hits(self, vertices):
        return torch.as_tensor(intersections(vertices.detach().numpy(),self.faces_np),dtype=torch.long).reshape(-1,2)


def whole_counts(vertices, faces, labels):
    pairs = np.asarray(intersections(vertices,faces),dtype=int).reshape(-1,2)
    return pair_counts(pairs, labels)


def pair_counts(pairs, labels):
    tags = labels[pairs]
    hands = np.isin(tags,HAND_LABELS)
    internal = hands.all(1) & (tags[:,0]==tags[:,1])
    return dict(total=len(pairs),hand_internal=int(internal.sum()),hand_external=int((hands.any(1)&~internal).sum()))


def witnessed_hits(vertices, faces, witnesses):
    """Recheck known nonadjacent face pairs with the same broad and narrow predicates."""
    a, b = vertices[faces[witnesses]].transpose(1,0,2,3)
    overlap = ((a.min(1) <= b.max(1)) & (b.min(1) <= a.max(1))).all(1)
    a, b = a[overlap], b[overlap]
    return witnesses[overlap][cuts(a,b) | cuts(b,a)]


def evaluate_state(problem,surface,arm,pose):
    # The SMPL-X layer, root, translation and rest skeleton are fixed throughout this search.
    # ArmMesh.model with empty wrist targets reads local rotations and the fixed rig.
    local = np.concatenate([arm.local[:1].numpy(),mat(pose[:21]),np.tile(np.eye(3),(3,1,1)),mat(pose[23:]+arm.mean)])
    arm.local = as_t(local)
    state = arm.model(ref.ZERO,ref.ZERO[:,0])
    hits = surface.hits(state[0])
    data = problem.measure(state,hits,True)
    _,angle = surface.edge_values(state[0])
    for n,side in enumerate(ref.SIDES):
        side_angles = angle[surface.edge_sides==n]
        for threshold in (45,60):
            data['shoulder'][side]['absolute_over'+str(threshold)] = int((side_angles>threshold).sum())
    return data


def arm_candidates(n, body, hand, rest, problem, base, world, surface, mesh, attach, matched, stats):
    side = ref.SIDES[n]
    b,h = [base[k]['shoulder'][side] for k in ('body','hand')]
    if min(b['absolute_over60'],b['arm_trunk'])==0:
        return []
    c,s,e,w = 13+n,*ref.elbow_model.CHAINS[n]
    frame = ref.elbow_model.Elbow(rest,n)
    ms,me,mw = mat(hand[[s-1,e-1,w-1]])
    mc = mat(body[c-1])
    clav_axis = ref.elbow_model.unit(rest[s]-rest[c])
    previous = base['hand']['elbow'][side]['hinge_to_stereo_plane_deg']
    hinge = problem.hinge

    @lru_cache(None)
    def upper_trial(a):
        upper = mat(np.deg2rad(a)*frame.upper)
        possible = True
        if previous is not None:
            axis = hinge.basis[n,:,2]*hinge.sign[n,0]
            direction = as_t(world[s]@upper)@axis
            error = float(torch.rad2deg(angle_between(direction,hinge.normal[n])))
            # Child compensation cancels the collar rotation. Leave boundary cases to the original guard.
            possible = error <= previous+3.001
        return upper,possible

    @lru_cache(None)
    def forearms(a, step):
        upper,_ = upper_trial(a)
        fs = np.arange(-100,101,step)
        fore = mat(np.deg2rad(fs[:,None])*frame.distal)
        elbow = Rotation.from_matrix(upper.T@me@fore)
        wrist = Rotation.from_matrix(fore.transpose(0,2,1)@mw)
        angles = frame.decompose(elbow.as_matrix())
        valid = ref.elbow_model.legal(angles) & (np.rad2deg(elbow.magnitude())<=float(problem.arm_caps[4+n])+.02)
        if matched:
            valid &= np.rad2deg(wrist.magnitude())<=100
        return list(zip(fs[valid],elbow.as_rotvec()[valid]))

    edges = surface.edges[surface.edge_sides==n]
    nominal = surface.nominal[surface.edge_sides==n]

    def meshes_pass(pose,reference):
        v = as_t(mesh(pose)[0])
        # The same edge-length ratios and quantiles as ShoulderSurface.measure.
        a,bv = v[edges].unbind(1)
        ratios = torch.linalg.vector_norm(a-bv,dim=-1) / nominal
        stretch = 100*float(torch.quantile(ratios,.95)-1)
        if stretch > reference['stretch_p95_pct'] + ref.SHAPE_SLACK['stretch_p95_pct']:
            return None
        compression = 100*float(1-torch.quantile(ratios,.05))
        if compression > reference['compression_p95_pct'] + ref.SHAPE_SLACK['compression_p95_pct']:
            return None
        _,angles = surface.edge_values(v)
        if int(((surface.edge_sides==n)&(angles>60)).sum())>=reference['absolute_over60']:
            return None
        row = surface.measure(v,surface.hits(v))[side]
        row['absolute_over60'] = int(((surface.edge_sides==n)&(angles>60)).sum())
        return row if ref.acceptable(row,reference) else None

    def search(step, plane_pass, first_only):
        found = []
        for t in range(-60,61,step):
            clav = mat(np.deg2rad(t)*clav_axis)
            collar = Rotation.from_matrix(mc@clav)
            if np.rad2deg(collar.magnitude())>float(problem.arm_caps[n])+.02:
                continue
            for a in range(-180,180,step):
                if abs(a)>145:
                    continue
                upper,possible = upper_trial(a)
                if possible!=plane_pass:
                    continue
                shoulder = Rotation.from_matrix(clav.T@ms@upper)
                if np.rad2deg(shoulder.magnitude())>float(problem.arm_caps[2+n])+.02:
                    continue
                for f,elbow_rv in forearms(a,step):
                    if step<10 and t%10==a%10==f%10==0:
                        continue
                    stats['single_trials'] += 1
                    trial = body.copy()
                    trial[[c-1,s-1,e-1]] = [collar.as_rotvec(),shoulder.as_rotvec(),elbow_rv]
                    row = meshes_pass(trial,b)
                    if row is None:
                        continue
                    attached = attach(trial)
                    out = row if np.array_equal(attached,trial) and b==h else meshes_pass(attached,h)
                    if out is None or np.rad2deg(np.linalg.norm(attached[w-1]))>100.01:
                        continue
                    if first_only:
                        return [True]
                    score = sum(out[k]/max(h[k],1) for k in ('arm_trunk','absolute_over60','deep_contact_area_mm2'))
                    found.append((score,t,a,int(f),trial))
        return found

    if not any(upper_trial(a)[1] and forearms(a,5) for a in range(-145,146,5)):
        return []
    coarse = search(10,True,False)
    if coarse:
        stats['grid_step_deg'] = 10
        return sorted(coarse,key=lambda x:x[:3])
    # A local coarse survivor that fails the later hinge guard STILL prevents a fine search.
    # One witness proves the whole side cannot contribute to a winning pair.
    if search(10,False,True):
        return []
    stats['grid_step_deg'] = 5
    return sorted(search(5,True,False),key=lambda x:x[:3])


def select(choice, v8h_pose, *, case, matched_hands, model, camera_type, cameras, cfg, mesh, attach):
    """Return (final_pose, receipt) given a completed v8h frame; None denotes v8h fallback."""
    if choice is not None:
        return v8h_pose, dict(status='v8h_selected', choice=choice)
    started = monotonic()
    body, pack = case['body'], case['pack']
    hand = v8h_pose
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face,np.int32)
    labels = ref.proj.groups(layer,faces)
    rest = (layer.J_regressor @ layer.v_template).numpy().astype(float)
    vb, _ = mesh(body)
    vh, jh = mesh(hand)
    surface = Surface(faces,labels,layer.v_template.numpy(),rest,vb)
    hinge = ref.Hinge(rest,case['row']['points'],cameras,case['views'])
    problem = ref.Problem(case,pack,model,camera_type,cfg,None,surface,hinge,True)

    arm = ref.ArmMesh(layer,body,pack,{})
    def evaluate(pose):
        return evaluate_state(problem,surface,arm,pose)

    baseline = evaluate(body)
    base = {'body':baseline,'hand':baseline if np.array_equal(body,hand) else evaluate(hand)}
    whole = whole_counts(vh,faces,labels)
    world = ref.prior.fk(body,pack,rest,layer.parents.numpy())[1]
    candidates = [[],[]]
    audit = {}
    for side in ref.SIDES:
        h = base['hand']['shoulder'][side]
        audit[side] = dict(flagged=all(h[k]>0 for k in ('arm_trunk','deep_count','absolute_over60')),single_trials=0)
    order = sorted(range(2),key=lambda i:(not audit[ref.SIDES[i]]['flagged'],
                   base['body']['shoulder'][ref.SIDES[i]]['arm_trunk']))
    for n in order:
        side = ref.SIDES[n]
        if audit[side]['flagged']:
            candidates[n] = arm_candidates(n,body,hand,rest,problem,base,world,surface,mesh,attach,
                                            side in matched_hands,audit[side])
            audit[side]['joint_eligible'] = len(candidates[n])
            if not candidates[n]:
                break
        else:
            candidates[n] = [(0,0,0,0,body)]
    coarse_seconds = monotonic()-started
    selected = None
    combined = 0
    flagged = any(info['flagged'] for info in audit.values())
    ranked = merge(*(product([left], candidates[1]) for left in candidates[0]),
                   key=lambda pair: pair[0][0]+pair[1][0]) if flagged else ()
    def stage_passes(candidate,stage):
        return candidate['feasible'] and all(
            ref.acceptable(candidate['shoulder'][s],base[stage]['shoulder'][s],audit[s]['flagged'])
            for s in ref.SIDES)

    witnesses = None
    witnessed_rejections = 0
    for left,right in ranked:
        trial = body.copy()
        for n, entry in enumerate((left,right)):
            idx = [12+n,15+n,17+n]
            trial[idx] = entry[4][idx]
        attached = attach(trial)
        combined += 1
        vertices = None
        if witnesses is not None:
            vertices = mesh(attached)[0]
            hits = witnessed_hits(vertices,faces,witnesses)
            lower = pair_counts(hits,labels)
            if any(lower[k]>whole[k] for k in whole):
                witnessed_rejections += 1
                continue
        before = evaluate(trial)
        if not stage_passes(before,'body'):
            continue
        after = before if np.array_equal(trial,attached) else evaluate(attached)
        if not stage_passes(after,'hand'):
            continue
        if any(after['elbow'][s]['hinge_to_stereo_plane_deg'] is not None and
               after['elbow'][s]['hinge_to_stereo_plane_deg']>base['hand']['elbow'][s]['hinge_to_stereo_plane_deg']+3 for s in ref.SIDES):
            continue
        if vertices is None:
            vertices = mesh(attached)[0]
        hits = np.asarray(intersections(vertices,faces),dtype=int).reshape(-1,2)
        vi = pair_counts(hits,labels)
        if any(vi[k]>whole[k] for k in vi):
            # Use a small, decisive subset when the hand alone exceeds its budget.
            # Every retained pair is recomputed on the next candidate's own vertices.
            if vi['hand_internal'] > whole['hand_internal']:
                tags = labels[hits]
                witnesses = hits[(tags[:,0]==tags[:,1]) & np.isin(tags[:,0],HAND_LABELS)]
            else:
                witnesses = hits
            continue
        selected = dict(body=before,hand=after,whole=vi,axial_deg=[left[1:4],right[1:4]])
        break

    receipt = dict(status='unresolved' if flagged else 'screen_pass', audit=audit,
                   witnessed_rejections=witnessed_rejections, combinations_checked=combined, whole_v8h=whole, coarse_seconds=coarse_seconds,
                   joint_seconds=monotonic()-started-coarse_seconds)
    if selected is None:
        return hand, receipt
    receipt.update(status='repaired', coarse=selected)
    pose, refinement = ref.refine(trial, attached, selected, base, audit, rest, problem, hinge,
                              surface, mesh, faces, labels, matched_hands, evaluate)
    if refinement is not None:
        receipt.update(status='refined', fine=refinement)
    v,j = mesh(pose)
    delta = float(1000*np.max(np.linalg.norm(j[:22]-jh[:22],axis=1)))
    worlds = [ref.prior.fk(p,pack,rest,layer.parents.numpy())[1] for p in (hand,pose)]
    palm = {s:ref.prior.angle(worlds[1][20+i]@worlds[0][20+i].T) for i,s in enumerate(ref.SIDES) if s in matched_hands}
    for i,s in enumerate(ref.SIDES):
        if s not in matched_hands and not np.array_equal(pose[19+i],hand[19+i]):
            raise ValueError('unmatched wrist changed')
    final = (refinement or selected)['hand']
    pixel_delta = max(abs(final['pixels'][k]-base['hand']['pixels'][k])
                      for k in ('body_px','shoulder_px','elbow_px','wrist_px'))
    if delta>=.01 or max(palm.values(),default=0.)>=.001 or pixel_delta>=.01 or not np.array_equal(pose[23:],hand[23:]):
        raise ValueError('joint, pixel or hand invariant failed')
    receipt.update(max_joint_delta_mm=delta, matched_palm_delta_deg=palm, max_pixel_delta=pixel_delta)
    return pose,receipt
