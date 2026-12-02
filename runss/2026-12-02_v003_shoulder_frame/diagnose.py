"""Re-render the archived body and hand attachment in the delivery camera."""
import os
import sys
import json
import hashlib
from pathlib import Path

import cv2
import numpy as np

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
SOURCE = ROOT / 'runs/2026-12-02_video003_v8h_5s'
sys.path[:0] = [str(SOURCE), str(ROOT/'runss/2026-12-02_video004_new_arms')]
os.environ['V8H_BATCH'] = 'b0260'
from paths_local import OUT, SIDES, read
from body_job import module
import arm_job
from fit_arms import SLACK, prior

KEY = 'v003_f0277'


def main():
    cv2.setNumThreads(1)
    early = arm_job.early
    early.CLIP = '003'
    early.torch.set_num_threads(1)
    src = early.src
    src.OUT = OUT
    cases, _ = arm_job.inputs()
    case = cases[KEY]
    orig, pack = case['body'], case['pack']
    model, _ = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    parts = np.asarray(model.face, np.int32)
    means = layer.pose_mean.numpy().reshape(-1, 3)[25:]
    neutral = np.zeros((53, 3), np.float32)
    neutral[23:] = -means
    _, rh = src.mesh(layer, neutral, dict(betas=np.zeros(10), global0=np.zeros(3)))
    rest = (layer.J_regressor @ layer.v_template).numpy().astype(float)
    samples = read(OUT/'evidence/hands.json')['samples'][KEY]
    receipts = early.gate.receipts_for_attachment(KEY, samples)
    rotations = prior.fk(orig, pack, rest, layer.parents.numpy())[1]
    hand = src.attach(orig, layer, means, rh, case['views'], receipts, KEY, rotations)[0]
    floor = module('shoulder_floor_views', ROOT/'runs/2026-12-02_arm_wrist_floor_views/render.py')
    patches = np.asarray(read(floor.PATCHES)['neutral_sole_vertex_patches'])
    meta = read(OUT/'panels'/(KEY+'.json'))
    assert meta['choice'] is None
    floor.SCALE = 247
    rows = []
    for label, pose in [('D v3 body', orig), ('Final with WiLoR', hand)]:
        vertices, _ = src.mesh(layer, pose, pack)
        v = (vertices-np.asarray(meta['origin'])) @ np.asarray(meta['basis'])
        crops = []
        full = []
        for title, mesh, x0, x1 in [('Front', v, 124, 285), ('Side', v @ floor.SIDE, 184, 315)]:
            im = floor.panel(mesh, parts, patches)
            hdr = np.full((34, floor.W, 3), 42, np.uint8)
            cv2.putText(hdr, title, (15,23), cv2.FONT_HERSHEY_SIMPLEX,.55,(246,246,246),1,cv2.LINE_AA)
            full.append(np.vstack((hdr,im)))
            crops.append(im[122:214,x0:x1])
        row = cv2.resize(np.hstack(crops), None, fx=2, fy=2)
        hdr = np.full((28,row.shape[1],3),45,np.uint8)
        cv2.putText(hdr,label+'     |     Front / Side',(8,20),cv2.FONT_HERSHEY_SIMPLEX,.52,(248,248,248),1,cv2.LINE_AA)
        rows.append(np.vstack((hdr,row)))
    cv2.imwrite(str(RUN/'assets/shoulders.jpg'),np.vstack(rows))
    panel = OUT/'panels'/(KEY+'.jpg')
    (RUN/'assets/frame277.jpg').write_bytes(panel.read_bytes())
    assert hashlib.sha256(panel.read_bytes()).hexdigest() == meta['image_sha256']
    archive = cv2.imread(str(panel))
    diff = abs(np.hstack(full).astype(float)-archive)
    assert diff.mean() < 1
    d = read(OUT/(KEY+'_forearm.json'))
    controls = read(OUT/'evaluation.json')['cases'][KEY]['metrics']
    controls = {k:v for k,v in controls.items() if k.startswith('hinge_')}
    limit = {k:d['base']['pixels'][k]+s for k,s in SLACK.items()}
    records = {k:dict(pixels=v['pixels'], exceeded=[p for p,cap in limit.items() if v['pixels'][p]>cap],
                      sides=v['sides'],elbow=v['elbow']) for k,v in controls.items()}
    frames = read(SOURCE/'evidence/frames.json')
    neighbors = []
    for i in range(274,281):
        folder = OUT.parent/f'b{i//20*20:04}'
        key = f'v003_f{i:04}'
        data = read(folder/(key+'_forearm.json'))
        p = read(folder/'panels'/(key+'.json'))
        final = data['hand_base'] if p['choice'] is None else data['trials'][p['choice']]['hand']
        neighbors.append(dict(**frames[i], metrics=final['sides'],locals=p['locals']))
    encoded = read(SOURCE/'evidence/encoded.json')
    assert hashlib.sha256((ROOT/encoded['file']).read_bytes()).hexdigest() == encoded['sha256']
    evidence = dict(frame=frames[277], next_pts=frames[278]['pts_ticks'], encoded=encoded,
                    render_mae_after_jpeg=float(diff.mean()), panel=meta, before=d['base'], after=d['hand_base'],
                    pixel_limits=limit, starts=records, trials=len(d['trials']), neighbors=neighbors)
    (RUN/'evidence/diagnosis.json').write_text(json.dumps(evidence,indent=2)+'\n')


if __name__ == '__main__':
    main()
