"""Verify and render all body and WiLoR stages on the frozen Video 004 pairs."""
from hashlib import sha256
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import torch

from fit_arms import KEYS, SLACK, SHAPE_SLACK, STEPS, WEIGHTS
from geometry_terms import RADIUS_M, SHALLOW_MM, AREA_ALLOWANCE_MM2, OUT, RUN, cone, gate, mat, proj, src
from egosmplx_pipeline.io import read, sha, write

MODES = ('original','body_without_hinge','body_with_hinge','wilor_direct','corrected_wilor_direct','final')
DISPLAY = {'Original D v3':'original', 'Constrained body':'body_with_hinge',
           'Original + WiLoR':'wilor_direct', 'Constrained + WiLoR':'final'}


def pooled(records, label):
    rows = [c['variants'][label] for c in records]
    shoulder = [s for row in rows for s in row['shoulder'].values()]
    data = {n: sum(s[n] for s in shoulder) for n in
            ('count','arm_trunk','deep_count','depth_above_mm','deep_contact_area_mm2','new_sharp_edges')}
    data.update({n:float(np.mean([s[n] for s in shoulder])) for n in
                 ('max_depth_mm','stretch_p95_pct','compression_p95_pct','fold_p95_deg')})
    data['shoulder_max_depth_mm'] = max(s['max_depth_mm'] for s in shoulder)
    data['body_rmse_px'] = float(np.sqrt(sum(r['pixels']['sum_sq_px'] for r in rows)/sum(r['pixels']['n'] for r in rows)))
    for point in ('shoulder','elbow','wrist'):
        data[point+'_mean_frame_rmse_px'] = float(np.mean([r['pixels'][point+'_px'] for r in rows]))
    for group in ('total','hand_internal','hand_external'):
        data['whole_mesh_'+group] = sum(r['whole_mesh'][group] for r in rows)
    aligned = [(c['hinge_stereo'][i]['weight'], r['elbow'][side]['hinge_to_stereo_plane_deg'])
               for c,r in zip(records,rows) for i,side in enumerate(('left','right'))
               if r['elbow'][side]['hinge_to_stereo_plane_deg'] is not None]
    data['hinge_error_weighted_deg'] = float(np.average([p[1] for p in aligned],weights=[p[0] for p in aligned]))
    data['hinge_observed_sides'] = len(aligned)
    data['elbow_abs_side_bend_mean_deg'] = float(np.mean([abs(e['side_bend_deg']) for r in rows for e in r['elbow'].values()]))
    angles = [v for r in rows for v in r['wrist_angle_to_wilor_deg'].values()]
    data.update(wilor_sides=len(angles),max_wrist_angle_deg=max(angles) if angles else None)
    return data


def geometry(key, layer, faces, labels, row, case, prepared, grids):
    pose_path = OUT/'controlled'/f'{key}.npz'
    assert sha(pose_path)==row['pose_sha256']
    with np.load(pose_path) as f:
        poses = {k:f[k] for k in MODES}
        pack = {k:f[k] for k in ('betas','global0')}
    assert np.array_equal(poses['original'],case['body'])
    assert all(np.array_equal(pack[k],case['pack'][k]) for k in pack)
    assert all(np.array_equal(p[21:23],poses['original'][21:23]) for p in poses.values())
    meshes = {name:src.mesh(layer,poses[label],pack)[0] for name,label in DISPLAY.items()}
    obj = OUT/'export'/f'{key}_cam3_m.obj'
    meshes['Constrained + WiLoR'] = cone.save_obj(obj,meshes['Constrained + WiLoR'],faces)
    root = mat(poses['original'][21])@mat(pack['global0'])
    photos = []
    for i,eye in enumerate(src.SIDES):
        path = gate.OUT/'images'/f'{key}_{eye}.png'
        assert sha(path)==prepared['cases'][key]['images'][i]
        photos.append(cv2.imread(str(path)))
    rendered = cone.base.render(key,meshes,faces,root,labels,case['views'],
                                photos,list(map(read,gate.cameras())),grids)
    return dict(obj=dict(path=obj.name,sha256=sha(obj)),**rendered)


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    (RUN/'assets').mkdir(exist_ok=True)
    (OUT/'export').mkdir(exist_ok=True)
    cases, fits = gate.inputs()
    prepared = read(gate.RUN/'evidence/inputs.json')
    assert [sha(c) for c in gate.cameras()]==prepared['cameras']
    model,_ = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face,np.int32)
    labels = np.zeros(len(faces), np.uint8)
    parts = proj.groups(layer,faces)
    for i,p in enumerate(('head','L_hand','R_hand'),1):
        labels[parts==p]=i
    cone.base.proj.RUN = RUN
    proj.RUN = RUN
    records, grids = [],{}
    pilot = [read(OUT/'fit'/f'{key}.json') for key in KEYS]
    for key in KEYS:
        row = read(OUT/'controlled'/f'{key}.json')
        assert row['pair']==key and row['steps']==STEPS and row['exit_status']==0 and row['controlled']
        assert row['inputs']['body_fits']==fits
        hand_checks = row['variants']['final']['whole_mesh'],row['variants']['wilor_direct']['whole_mesh']
        assert all(hand_checks[0][name] <= hand_checks[1][name] for name in ('hand_internal','hand_external'))
        row['rendered'] = geometry(key,layer,faces,labels,row,cases[key],prepared,grids)
        records.append(row)
        write(RUN/'evidence/cases'/f'{key}.json',row)
        print(key, 'rendered', flush=True)
    archive = OUT/'video004_shoulder_hinge_OBJ.zip'
    with ZipFile(archive,'x',ZIP_DEFLATED) as z:
        for r in records:
            name = r['rendered']['obj']['path']
            z.write(OUT/'export'/name,name)
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==len(KEYS)
        assert all(sha256(z.read(r['rendered']['obj']['path'])).hexdigest()==r['rendered']['obj']['sha256'] for r in records)
    modes = {name:pooled(records,name) for name in MODES}
    changed = {}
    for earlier,later in (('original','body_with_hinge'),('wilor_direct','final'),('body_without_hinge','body_with_hinge')):
        results = []
        for c in records:
            before,after = [c['variants'][k]['shoulder'] for k in (earlier,later)]
            results.append([sum(after[e][n]-before[e][n] for e in ('left','right'))
                            for n in ('count','deep_count','depth_above_mm')])
        changed[f'{earlier}_to_{later}'] = [
            dict(better=sum(r[i]<-1e-6 for r in results),
                 worse=sum(r[i]>1e-6 for r in results)) for i in range(3)]
    for a,b in zip(records,pilot):
        assert a['pair']==b['pair'] and a['variants']['original']['pixels']==b['variants']['original']['pixels']
        assert a['variants']['original']['shoulder']==b['variants']['original']['shoulder']
    write(RUN/'evidence/results.json',dict(summary=modes, comparison=changed, total_pairs=len(records),
          pilot_summary={name:pooled(pilot,name) for name in MODES},
          cases={r['pair']:sha(RUN/'evidence/cases'/f"{r['pair']}.json") for r in records},
          parameters=dict(weights=dict(WEIGHTS,hinge=2.5*WEIGHTS['hinge']),stages_steps=STEPS,shallow_mm=SHALLOW_MM,
                          affected_area_allowance_mm2=AREA_ALLOWANCE_MM2,shoulder_radius_m=RADIUS_M,
                          pixel_slack=SLACK,shape_slack=SHAPE_SLACK),
          archive=dict(file=archive.name,sha256=sha(archive),objects=len(records)),
          hand_fallback=[r['pair'] for r in records if r['hand_fallback']],
          final_hand_collision_fallback=[r['pair'] for r in records if r['optimization']['final']['used_original_fallback']],
          hand_body_fraction={r['pair']:r['hand_body_fraction'] for r in records},exit_status=0))
    print('summary',modes,flush=True)


if __name__=='__main__':
    main()
