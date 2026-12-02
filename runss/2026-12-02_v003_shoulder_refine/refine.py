"""Refine the worse shoulder around a previously accepted fallback repair."""
import json
from collections import Counter
from pathlib import Path
from itertools import product
import sys

RUN = Path(__file__).resolve().parent
PREV = RUN.parent/'2026-12-02_v003_shoulder_repair'
sys.path.insert(0, str(PREV))
from repair import (arm_job, ROOT, OUT, SIDES, read, sha, module, cv2, np, torch, Rotation,
                    Hinge, ShoulderSurface, elbow_model, Problem, prior, proj, full_counts,
                    surface_metrics, ArmMesh, ZERO, SHAPE_SLACK, acceptable)

KEY = 'v003_f0277'
DEST = ROOT/'outputs/v003_shoulder_refine'
METRICS = ('arm_trunk','count','deep_count','absolute_over60','deep_contact_area_mm2','depth_above_mm')


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    early = arm_job.early
    early.CLIP = '003'
    src = early.src
    src.OUT = OUT
    cases,_ = arm_job.inputs()
    _,cfg,_ = arm_job.baseline()
    case = cases[KEY]
    orig,pack = case['body'],case['pack']
    meta = read(OUT/'panels'/(KEY+'.json'))
    previous = read(PREV/'evidence'/(KEY+'.json'))
    posefile = ROOT/'outputs/v003_shoulder_repair'/(KEY+'_pose.npy')
    assert sha(posefile)==previous['local_pose_sha256']
    hand = np.load(posefile)
    body = orig.copy()
    body[:19] = hand[:19]
    model,Camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face,np.int32)
    labels = proj.groups(layer,faces)
    rest = (layer.J_regressor@layer.v_template).numpy().astype(float)
    mesh = lambda p: src.mesh(layer,p,pack)
    surf = ShoulderSurface(faces,labels,layer.v_template.numpy(),rest,mesh(orig)[0])
    hinge = Hinge(rest,case['row']['points'],[Camera(p) for p in early.gate.cameras()],case['views'])
    problem = Problem(case,pack,model,Camera,cfg,None,surf,hinge,True)
    def detail(p):
        state = ArmMesh(layer,p,pack,{}).model(ZERO,ZERO[:,0])
        row = problem.measure(state,surf.hits(state[0]),True)
        row['shoulder'] = surface_metrics(surf,state[0].numpy())
        return row
    base = {k:detail(p) for k,p in [('body',body),('hand',hand)]}
    for k in base:
        for side in SIDES:
            assert all(abs(base[k]['shoulder'][side][m]-previous['selected'][k]['shoulder'][side][m])<.01 for m in METRICS)
    n = max(range(2),key=lambda i:base['hand']['shoulder'][SIDES[i]]['arm_trunk'])
    side = SIDES[n]
    s,e,w = elbow_model.CHAINS[n]
    c = 13+n
    frame = elbow_model.Elbow(rest,n)
    axis = elbow_model.unit(rest[s]-rest[c])
    rc,rs,re,rw = Rotation.from_rotvec(hand[[c-1,s-1,e-1,w-1]]).as_matrix()
    cnt = Counter()
    pool = []
    initial = np.array(previous['selected']['axial_deg'][n])
    def shoulders_ok(measured,stage):
        for arm in SIDES:
            ref = base[stage]['shoulder'][arm]
            other = measured[arm]
            failed = [k for k in METRICS if other[k]>ref[k]+1e-3]
            cnt.update(stage+'_'+arm+'_'+k for k in failed)
            if failed:
                return False
            if any(other[k]>ref[k]+sl for k,sl in SHAPE_SLACK.items() if k!='new_sharp_edges'):
                return False
        return True
    for steps in sorted(set(product(range(-10,11,2),repeat=3)) | set(product(range(-4,5),repeat=3))):
        cnt['grid'] += 1
        if (np.abs(initial+steps)>[60,145,100]).any():
            continue
        ca,ua,fa = [Rotation.from_rotvec(np.deg2rad(v)*axis0).as_matrix() for v,axis0 in zip(steps,(axis,frame.upper,frame.distal))]
        rots = [rc@ca,ca.T@rs@ua,ua.T@re@fa,fa.T@rw]
        angles = np.rad2deg(Rotation.from_matrix(rots).magnitude())
        if (angles > [problem.arm_caps[n].item()+.02,problem.arm_caps[2+n].item()+.02,problem.arm_caps[4+n].item()+.02,previous['wrist_deg'][1][n]+.001]).any() or not elbow_model.legal(frame.decompose(rots[2])):
            continue
        cnt['angles_ok'] += 1
        trial = body.copy()
        trial[[c-1,s-1,e-1]] = Rotation.from_matrix(rots[:3]).as_rotvec()
        post = hand.copy()
        post[:19] = trial[:19]
        post[w-1] = Rotation.from_matrix(rots[3]).as_rotvec()
        after = surface_metrics(surf,mesh(post)[0])
        if after[side]['arm_trunk']>=base['hand']['shoulder'][side]['arm_trunk']:
            continue
        cnt['right_crossing_improves'] += 1
        # Preserve the original repair's before/after requirements against the original fallback.
        if not all(acceptable(after[arm],previous['base']['hand']['shoulder'][arm]) for arm in SIDES):
            continue
        # Compare visible final shoulder outcomes against the previously delivered repair.
        if any(after[arm][m]>base['hand']['shoulder'][arm][m]+.001 for arm in SIDES
               for m in ('arm_trunk','absolute_over60','deep_contact_area_mm2','deep_count')):
            continue
        before = surface_metrics(surf,mesh(trial)[0])
        if not all(acceptable(before[arm],previous['base']['body']['shoulder'][arm]) for arm in SIDES):
            continue
        strict = shoulders_ok(after,'hand') and shoulders_ok(before,'body')
        pre, final = detail(trial),detail(post)
        if not pre['feasible'] or not final['feasible']:
            continue
        if final['elbow'][side]['hinge_to_stereo_plane_deg']>base['hand']['elbow'][side]['hinge_to_stereo_plane_deg']+3:
            continue
        score = sum(after[side][k]/base['hand']['shoulder'][side][k] for k in ('arm_trunk','absolute_over60','deep_contact_area_mm2'))
        # Frozen v8h wrist priority, then sharp-edge/plane tiebreak on this pool.
        tie = 0.
        for record in (pre,final):
            weights = [v['weight'] for v in hinge.observations]
            plane = np.average([record['elbow'][a]['hinge_to_stereo_plane_deg'] for a in SIDES],weights=weights)
            tie += sum(row['new_sharp_edges'] for row in record['shoulder'].values())+.3*plane
        pool.append(dict(strict=strict,steps=steps,wrist=float(np.rad2deg(np.linalg.norm(post[19:21],axis=1)).mean()),
                         tie=float(tie),surface=float(score),pose=post,body=pre,hand=final))
    chosen = {}
    checked = {}
    for sort_key in ('wrist','surface'):
        for x in sorted(pool,key=lambda x:(x[sort_key],x['tie'])):
            key = x['steps']
            if key not in checked:
                checked[key] = full_counts(mesh(x['pose'])[0],faces,labels)
            if all(v<=previous['selected']['whole'][k] for k,v in checked[key].items()):
                chosen[sort_key] = x
                break
    result = dict(input=sha(posefile),baseline=base,whole_before=previous['selected']['whole'],
                  previous_wrist=previous['wrist_deg'][1],side=side,counts=dict(cnt),pool_size=len(pool),strict_in_pool=sum(x['strict'] for x in pool),
                  full_checks=[dict(steps=k,whole=v) for k,v in checked.items()], selected={})
    floor = module('floor_refine',ROOT/'runs/2026-12-02_arm_wrist_floor_views/render.py')
    floor.SCALE = 247
    patches = np.asarray(read(floor.PATCHES)['neutral_sole_vertex_patches'])
    rows = []
    for tag,p in [('Previous repair',hand)]+[(name,x['pose']) for name,x in chosen.items()]:
        v,j = mesh(p)
        if tag in chosen:
            x = chosen[tag]
            fk = lambda pose: prior.fk(pose,pack,rest,layer.parents.numpy())[1]
            palm = [prior.angle(fk(p)[k]@fk(hand)[k].T) for k in (20,21)]
            center = np.linalg.norm(j[:22]-mesh(hand)[1][:22],axis=1).max()*1000
            assert center<.01 and max(palm)<.001 and np.array_equal(hand[23:],p[23:])
            np.save(DEST/(tag+'.npy'),p)
            result['selected'][tag] = {**{k:v for k,v in x.items() if k!='pose'},'whole':checked[x['steps']],
                'joint_delta_mm':float(center),'palm_delta_deg':palm,'wrist_deg':np.rad2deg(np.linalg.norm(p[19:21],axis=1)).tolist()}
        vr = (v-np.array(meta['origin']))@np.array(meta['basis'])
        front,sideview = [floor.panel(q,faces,patches) for q in (vr,vr@floor.SIDE)]
        im = cv2.resize(np.hstack([front[114:220,110:310],sideview[114:220,165:320]]),None,fx=2,fy=2)
        title = np.full((28,im.shape[1],3),42,np.uint8)
        cv2.putText(title,tag+'   |   Front / Side',(10,20),0,.55,(250,250,250),1,cv2.LINE_AA)
        rows.append(np.vstack([title,im]))
    (RUN/'evidence/results.json').write_text(json.dumps(result,indent=2)+'\n')
    cv2.imwrite(str(RUN/'assets/comparison.jpg'),np.vstack(rows))
    print(result['counts'],len(pool),{k:v['steps'] for k,v in chosen.items()})


if __name__=='__main__':
    main()
