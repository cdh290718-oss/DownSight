"""Run the archived body and hand methods on a new manifest."""
import importlib.util
import shutil
import sys

import numpy as np
from paths_local import BASE, OLD, OUT, REAL, ROOT, RUN, SIDES, cameras, read, sha, write

FOLDER = OUT/'fit/0'


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prepare(prior):
    v3 = prior.v3
    manifest = read(ROOT/'configs/golden_d.2d-v3.json')
    assert all(sha(ROOT/f['path']) == f['sha256'] for f in manifest['locked_files'])
    calib = read(REAL/'evidence/calibration.json')
    assert [sha(p) for p in cameras()] == calib['converted']
    protocol = v3.base.OUT/'protocol.json'
    receipt = read(v3.base.RUN/'evidence/inputs.json')
    assert sha(protocol)==receipt['protocol_sha256']
    template_file = v3.base.OUT/'prepared.json'
    assert sha(template_file)==receipt['solver_input_sha256']
    template = read(template_file)['items'][0]['points']
    detection = read(RUN/'evidence/detection.json')
    assert sha(OUT/'predictions.json')==detection['predictions_sha256']
    predictions = read(OUT/'predictions.json')
    mapping = v3.prev.mapping()
    model, Camera = v3.ref.common.setup_model()
    cams = [Camera(p) for p in cameras()]
    layer = model.layer['neutral']
    rest = (layer.J_regressor @ layer.v_template).detach().numpy()
    offset = rest[15]-rest[[16,17]].mean(0)
    transform = np.asarray(calib['T'])
    views = {s:dict(camera=dict(left_to_view=t)) for s,t in zip(SIDES,(np.eye(4).tolist(),calib['T']))}
    rows, receipts = [], {}
    for frame in read(RUN/'evidence/frames.json'):
        key = frame['pair']
        channels, digests = [], []
        for eye in SIDES:
            p = OUT/'images'/f'{key}_{eye}.png'
            det = predictions[p.name]
            assert sha(p)==det['image_sha256']==frame['views'][eye]['frame']
            channels.append(np.asarray(det['xy'])[mapping])
            digests.append(sha(p))
        points = []
        for p,xy in zip(template,np.stack(channels, axis=1)):
            valid = ((xy>=0)&(xy<[1280,720])).all(1)
            points.append(dict({k:p[k] for k in ('name','index','native_index','group')},
                               xy=xy.tolist(),valid=valid.tolist(),accepted=False))
        row = dict(pair=key, condition='baseline',inputs=dict(views=views),points=points)
        seed,reason = v3.base.trial.body_seed(row,cams)
        if reason:
            seed = v3.base.shoulder_hip_recovery(row,cams,rest)
        shoulders = [prior.triangulate(next(p for p in points if p['name']==n),cams,transform)
                     for n in ('L_Shoulder','R_Shoulder')]
        head = np.mean([v for v,_ in shoulders],0)+seed@offset
        row.update(initial_body_rotation=seed.tolist(),head_position=head.tolist())
        rows.append(row)
        receipts[key]=dict(images=digests, shoulders=[s for _,s in shoulders],head_m=head.tolist(),seed_fallback=reason)
    write(FOLDER/'prepared.json',dict(items=rows))
    shutil.copyfile(protocol,FOLDER/'protocol.json')
    write(RUN/'evidence/inputs.json',dict(shards={'0':sha(FOLDER/'prepared.json')},cases=receipts,cameras=calib['converted'],prepared=sha(FOLDER/'prepared.json'),
          protocol=sha(protocol),detection=detection['predictions_sha256'],exit_status=0))


def inputs():
    rows = read(FOLDER/'prepared.json')['items']
    diag = read(FOLDER/'diagnostic_20000.json')
    selection = read(FOLDER/'selected.json')
    fit = read(FOLDER/'fit_complete.json')
    assert fit['steps']==20000 and fit['exit_status']==0 and all(diag['selected_feasible'])
    assert [r['pair'] for r in rows]==[r['pair'] for r in selection]==[d[0] for d in diag['ids']]
    cases={}
    with np.load(FOLDER/'selected.npz') as p:
        for row,sel in zip(rows,selection):
            i = sel['offset']+2
            assert 'failed' not in sel and not p['betas'][i].any()
            body = np.vstack([p[k][i].reshape(-1,3) for k in ('body_pose','delta','translation')]
                             +[np.zeros((30,3),dtype=p['body_pose'].dtype)])
            cases[row['pair']]=dict(row=row, body=body, pack={k:p[k][i] for k in ('betas','global0')},
                views=[np.array(row['inputs']['views'][s]['camera']['left_to_view']) for s in SIDES])
    return cases,dict(selected_sha256=sha(FOLDER/'selected.npz'),strict_converged=diag['convergence_pass'])


def main(job):
    if job=='hands':
        hands=module('matched_wilor',BASE/'predict_hands.py')
        # The archived entry reads its rectification relative to its run directory.
        rect='2026-11-27_vidihand2_wrist/evidence/video.json'
        hands.RUN,hands.OUT=RUN,OUT
        hands.read=lambda p: read(OLD/rect if p==RUN.parent/rect else p)
        hands.main()
        return
    prior=module('midshoulder',OLD/'2026-11-29_video003_midshoulder_native_wilor/fit.py')
    prior.torch.set_num_threads(1)
    v3=prior.v3
    v3.RUN,v3.OUT,v3.FIT=RUN,OUT,OUT/'fit'
    v3.ref.camera_files=cameras
    if job=='prepare':
        prepare(prior)
    elif job=='seed':
        renderer=module('wrist_seed',BASE/'render_results.py')
        renderer.RUN,renderer.OUT=RUN,OUT
        model,_=v3.ref.common.setup_model()
        cases,receipt=inputs()
        renderer.seed(model.layer['neutral'],cases,receipt)
    else:
        receipt=read(RUN/'evidence/inputs.json')
        assert sha(FOLDER/'prepared.json')==receipt['prepared'] and sha(FOLDER/'protocol.json')==receipt['protocol']
        sys.addaudithook(v3.base.fit.forbid_gt)
        {'fit':v3.fit,'select':v3.candidates}[job](0)


if __name__=='__main__':
    main(sys.argv[1])
