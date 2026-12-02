"""Screen fallback shoulders and search compensated axial rotations in the archived rig."""
import os
import sys
import json
from pathlib import Path
from itertools import product
from collections import Counter

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
DEST = ROOT/'outputs/v003_shoulder_repair'
SOURCE = ROOT/'runs/2026-12-02_video003_v8h_5s'
sys.path[:0] = [str(SOURCE), str(ROOT/'runss/2026-12-02_video004_new_arms')]
os.environ['V8H_BATCH'] = 'b0260'
from paths_local import OUT, SIDES, read, sha
from body_job import module
import arm_job
from geometry_terms import Hinge, ShoulderSurface, elbow_model, as_t
from fit_arms import Problem, prior, proj, full_counts, SHAPE_SLACK, ArmMesh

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


def main(ids):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    early = arm_job.early
    early.CLIP = '003'
    src = early.src
    src.OUT = OUT
    cases, _ = arm_job.inputs()
    _, cfg, _ = arm_job.baseline()
    model, camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face,np.int32)
    labels = proj.groups(layer,faces)
    rest = (layer.J_regressor @ layer.v_template).numpy().astype(float)
    cam = [camera(p) for p in early.gate.cameras()]
    means = layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral = np.zeros((53,3),np.float32)
    neutral[23:] = -means
    _, rh = src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    floor = module('shoulder_floor',ROOT/'runs/2026-12-02_arm_wrist_floor_views/render.py')
    floor.SCALE = 247
    patches = np.asarray(read(floor.PATCHES)['neutral_sole_vertex_patches'])
    samples = read(OUT/'evidence/hands.json')['samples']
    for i in ids:
        key = f'v003_f{i:04}'
        meta = read(OUT/'panels'/(key+'.json'))
        assert meta['choice'] is None
        case = cases[key]
        body, pack = case['body'], case['pack']
        def mesh(pose):
            return src.mesh(layer,pose,pack)
        def attach(pose):
            world = prior.fk(pose,pack,rest,layer.parents.numpy())[1]
            receipt = early.gate.receipts_for_attachment(key,samples[key])
            return src.attach(pose,layer,means,rh,case['views'],receipt,key,world)[0]
        hand = attach(body)
        vb, _ = mesh(body)
        vh, jh = mesh(hand)
        surface = ShoulderSurface(faces,labels,layer.v_template.numpy(),rest,vb)
        hinge = Hinge(rest,case['row']['points'],cam,case['views'])
        problem = Problem(case,pack,model,camera,cfg,None,surface,hinge,True)
        def evaluate(pose):
            state = ArmMesh(layer,pose,pack,{}).model(ZERO,ZERO[:,0])
            data = problem.measure(state,surface.hits(state[0]),True)
            data['shoulder'] = surface_metrics(surface,state[0].numpy())
            return data
        base = {'body':evaluate(body),'hand':evaluate(hand)}
        archived = read(OUT/(key+'_forearm.json'))
        for stage, name in [('body','base'),('hand','hand_base')]:
            for side in SIDES:
                measured, recorded = base[stage]['shoulder'][side], archived[name]['sides'][side]
                assert all(measured[k]==recorded[k] for k in ('absolute_over60','arm_trunk'))
        whole = full_counts(vh,faces,labels)
        assert whole==archived['whole_mesh_base']
        candidates = [[],[]]
        audit = {}
        for n, side in enumerate(SIDES):
            b = base['body']['shoulder'][side]
            h = base['hand']['shoulder'][side]
            flagged = h['arm_trunk']>0 and h['deep_count']>0 and h['absolute_over60']>0
            cnt = Counter()
            audit[side] = dict(flagged=flagged,counts=cnt)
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
                            if np.rad2deg(elbow.magnitude())>problem.arm_caps[4+n]+.02 or np.rad2deg(wrist.magnitude())>100:
                                continue
                            cnt['angle_pass'] += 1
                            trial = body.copy()
                            trial[[c-1,s-1,e-1]] = [collar.as_rotvec(),shoulder.as_rotvec(),elbow.as_rotvec()]
                            metrics = surface_metrics(surface,mesh(trial)[0])[side]
                            cnt.update('fail_'+k for k in COUNTS if metrics[k]>b[k])
                            cnt.update('fail_'+k for k,sl in SHAPE_SLACK.items() if k!='new_sharp_edges' and metrics[k]>b[k]+sl)
                            if not acceptable(metrics,b):
                                continue
                            cnt['body_surface_pass'] += 1
                            attached = attach(trial)
                            out = surface_metrics(surface,mesh(attached)[0])[side]
                            if not acceptable(out,h) or np.rad2deg(np.linalg.norm(attached[w-1]))>100.01:
                                continue
                            cnt['hand_surface_pass'] += 1
                            score = sum(out[k]/max(h[k],1) for k in ('arm_trunk','absolute_over60','deep_contact_area_mm2'))
                            candidates[n].append((score,t,a,f,trial))
            candidates[n].sort(key=lambda t:t[:3])
        selected = None
        combined = Counter()
        flagged = any(info['flagged'] for info in audit.values())
        pairs = product(*candidates) if flagged else ()
        for left,right in sorted(pairs, key=lambda pair:pair[0][0]+pair[1][0]):
            trial = body.copy()
            for n, entry in enumerate((left,right)):
                idx = [12+n,15+n,17+n]
                trial[idx] = entry[4][idx]
            attached = attach(trial)
            v,j = mesh(attached)
            before,after = evaluate(trial),evaluate(attached)
            combined['tested'] += 1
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
        if selected is None:
            v,j,attached = vh,jh,hand
        displacement = np.linalg.norm(j[:22]-jh[:22],axis=1)
        w0,w1 = [prior.fk(p,pack,rest,layer.parents.numpy())[1] for p in (hand,attached)]
        palm = [prior.angle(w1[k]@w0[k].T) for k in (20,21)]
        selected_status = 'repaired' if selected else ('unresolved' if flagged else 'screen_pass')
        if selected:
            assert displacement.max()<1e-5 and max(palm)<.05
            assert all(abs(selected['hand']['pixels'][k]-base['hand']['pixels'][k])<.01 for k in ('body_px','shoulder_px','elbow_px','wrist_px'))
            assert np.array_equal(hand[23:],attached[23:])
            np.save(DEST/(key+'_pose.npy'),attached)
        evidence = dict(status=selected_status,base=base,whole_before=whole,selected=selected,audit=audit,combined=combined,
                        max_joint_delta_mm=float(displacement.max()*1000),palm_delta_deg=palm,
                        wrist_deg=[[float(np.rad2deg(np.linalg.norm(p[t]))) for t in (19,20)] for p in (hand,attached)],
                        selected_input_sha256=sha(OUT/'fit/0/selected.npz'),panel_sha256=meta['image_sha256'],
                        local_pose_sha256=sha(DEST/(key+'_pose.npy')) if selected else None)
        (RUN/'evidence'/(key+'.json')).write_text(json.dumps(evidence,indent=2)+'\n')
        images = []
        full = []
        for label,vertices in [('Original v8h',vh),(selected_status,v)]:
            vr = (vertices-np.asarray(meta['origin']))@np.asarray(meta['basis'])
            panels = [floor.panel(vertices,faces,patches) for vertices in (vr,vr@floor.SIDE)]
            crop = cv2.resize(np.hstack([panels[0][114:220,110:310],panels[1][114:220,165:320]]),None,fx=2,fy=2)
            title = np.full((28,crop.shape[1],3),42,np.uint8)
            cv2.putText(title,f'{key}   {label}   |   Front / Side',(12,20),0,.55,(255,255,255),1,cv2.LINE_AA)
            images.append(np.vstack([title,crop]))
            full.append(np.hstack(panels))
        cv2.imwrite(str(RUN/'assets'/(key+'.jpg')),np.vstack(images))
        cv2.imwrite(str(RUN/'assets'/(key+'_full.jpg')),np.vstack(full))
        print(key,selected_status,audit,combined,flush=True)


if __name__=='__main__':
    main([int(arg) for arg in sys.argv[1:]])
