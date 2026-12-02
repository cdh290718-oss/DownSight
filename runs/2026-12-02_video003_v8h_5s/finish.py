"""Apply the frozen candidate guards and wrist ranking to the new observations."""
import numpy as np
import cv2
import sys
from paths_local import SOURCE, ROOT, OUT, SIDES, read, write
from body_job import module
import arm_job

def run(stage):
    early = arm_job.early
    early.CLIP = '003'
    early.torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if stage in ('early','measure'):
        {'early':early.main,'measure':arm_job.measure.main}[stage]()
        return
    assert stage == 'finish'
    # The frozen imports use the first positional argument as the clip identifier.
    sys.argv[1] = '003'
    sys.path.insert(0,str(ROOT/'runss/2026-12-02_arm_wrist_rank'))
    import rank
    selector = rank.old.selector
    selector.folds_pass = rank.old.skip_fold_count_veto
    floor = module('sole_views',ROOT/'runs/2026-12-02_arm_wrist_floor_views/render.py')
    patches = np.asarray(read(floor.PATCHES)['neutral_sole_vertex_patches'])
    src = early.src
    src.OUT = OUT
    model,_ = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face,np.int32)
    parts = rank.proj.groups(layer,faces)
    rest = (layer.J_regressor @ layer.v_template).numpy().astype(float)
    means = layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral = np.zeros((53,3),np.float32)
    neutral[23:] = -means
    _,rh = src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    checkpoints = dict(np.load(OUT/'checkpoints.npz'))
    samples = read(OUT/'evidence/hands.json')['samples']
    cases,_ = arm_job.inputs()
    for index,(key,case) in enumerate(cases.items()):
        result = OUT/'panels'/(key+'.json')
        if result.exists():
            continue
        trials_path = OUT/(key+'_forearm.json')
        if not trials_path.exists():
            selector.select(index,OUT)
        d = read(trials_path)
        original,pack = case['body'],case['pack']
        receipts = early.gate.receipts_for_attachment(key,samples[key])
        sides = [s for s in SIDES if samples[key][s]['status']=='WiLoR']
        def attach(body):
            rotations = rank.ref.prior.fk(body,pack,rest,layer.parents.numpy())[1]
            return src.attach(body,layer,means,rh,case['views'],receipts,key,rotations)[0]
        def candidate(t):
            mode,start,step = t['start'].split('_')
            group = early.MODES.index(mode)*len(early.SEEDS)+int(start)
            body = original.copy()
            body[:23] = checkpoints[step][group*len(cases)+index]
            for j,s in enumerate(SIDES):
                elbow = selector.elbow_model.Elbow(rest,j)
                angles = elbow.decompose(rank.mat(body[17+j]))
                twist = t['target_twist']
                angles[2] = d['base']['elbow'][s]['twist_deg'] if twist=='original' else twist
                body[17+j] = selector.rv(elbow.compose(angles))
            return attach(body)
        ranked = []
        for n,t in enumerate(d['trials']):
            if t['passes']:
                wrists = [t['hand']['sides'][s]['wrist_local_deg'] for s in sides]
                ranked.append((float(np.mean(wrists)) if wrists else 0.,rank.old.score(t),n))
        chosen = None
        pose = attach(original)
        for _,_,n in sorted(ranked):
            proposed = candidate(d['trials'][n])
            verts,_ = src.mesh(layer,proposed,pack)
            counts = rank.full_counts(verts,faces,parts)
            if all(counts[k]<=d['whole_mesh_base'][k] for k in ('total','hand_internal','hand_external')):
                chosen,pose = n,proposed
                break
        assert chosen is not None or d['selected'] is None
        verts,_ = src.mesh(layer,pose,pack)
        root = rank.mat(original[21]) @ rank.mat(pack['global0'])
        (v,),basis,origin = floor.floor_frame([verts],patches,root)
        # A modest shared margin keeps raised arms inside the same fixed viewport.
        floor.SCALE = 247
        panels = []
        for label,vertices in [('Front',v),('Side',v @ floor.SIDE)]:
            image = floor.panel(vertices,faces,patches)
            header = np.full((34,floor.W,3),42,np.uint8)
            cv2.putText(header,label,(15,23),cv2.FONT_HERSHEY_SIMPLEX,.55,(246,246,246),1,cv2.LINE_AA)
            panels.append(np.vstack((header,image)))
        path = result.with_suffix('.jpg')
        image_hash = floor.save(path,np.hstack(panels))
        write(result,dict(frame=key,choice=chosen,matched_hands=sides,locals=len(ranked),image_sha256=image_hash,
                          floor_clearance_mm=float(1000*v[:,1].min()),basis=basis.tolist(),origin=origin.tolist()))
        print('rendered',key,chosen,flush=True)
