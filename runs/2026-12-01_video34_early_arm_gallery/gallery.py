"""Render the body OBJ and stereo mesh after WiLoR for every adopted or fallback pose."""
import math
import shutil

import cv2
import numpy as np
import torch

from early_init import CLIP, OUT, RUN, gate, load_baseline, read, sha, src, write
from fit_arms import SIDES, full_counts, mat, prior, proj
from geometry_terms import cone

PREVIOUS = RUN.parents[1]/'outputs/video004_early_arm'
PREVIOUS_EVIDENCE = RUN.parent/'2026-12-01_video004_early_arm/evidence'


def aggregate(rows):
    weight = sum(r['weight'] for r in rows)
    return dict(
        plane_deg=sum((r['plane'] or 0)*r['weight'] for r in rows)/weight if weight else None,
        observations=sum(r['pixels']['n'] for r in rows),
        body_px=math.sqrt(sum(r['pixels']['sum_sq_px'] for r in rows)/sum(r['pixels']['n'] for r in rows)),
        **{k:sum(r[k] for r in rows) for k in ('count','deep','sharp')},
        abs_folds_60=sum(s['absolute_over60'] for r in rows for s in r['sides'].values()),
    )


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    rows,_,sources = load_baseline()
    cases,_ = gate.inputs()
    receipts = read(gate.RUN/'evidence/inputs.json')
    baseline_results = read(gate.RUN/'evidence/results.json')['cases']
    hand_samples = read(gate.RUN/'evidence/hands.json')['samples']
    model,_ = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    topology = np.asarray(model.face,np.int32)
    parts = proj.groups(layer,topology)
    labels = np.zeros(len(topology),np.uint8)
    for i,part in enumerate(('head','L_hand','R_hand'),1):
        labels[parts==part] = i
    means = layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral = np.zeros((53,3),np.float32)
    neutral[23:] = -means
    _,rest_hand = src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    rest = (layer.J_regressor@layer.v_template).detach().numpy().astype(float)
    parents = layer.parents.numpy()
    src.OUT = gate.OUT
    proj.RUN = OUT
    (OUT/'assets').mkdir(exist_ok=True)
    cameras = list(map(read,gate.cameras()))
    grids = {}
    results = {}
    overview = []
    for row in rows:
        key = row['pair']
        case = cases[key]
        pack,body = case['pack'],case['body']
        views = case['views']
        detections = gate.receipts_for_attachment(key,hand_samples[key])
        world = prior.fk(body,pack,rest,parents)[1]
        baseline_pose,_ = src.attach(body,layer,means,rest_hand,views,detections,key,world)
        before,_ = src.mesh(layer,baseline_pose,pack)
        original_obj = baseline_results[key]['obj']
        base_path = gate.OUT/'export'/original_obj['name']
        assert sha(base_path)==original_obj['sha256']
        reference,faces = src.load_obj(base_path)
        assert np.array_equal(faces,topology) and np.max(np.abs(reference-before))<1e-8
        common = OUT if CLIP=='003' else PREVIOUS
        selection = read(common/(key+'_forearm.json'))
        selected = selection['selected']
        candidate = selection['trials'][selected] if selected is not None else None
        final_metrics = selection['hand_base'] if candidate is None else candidate['hand']
        full = selection['whole_mesh_base'] if candidate is None else candidate['whole_mesh']
        if CLIP=='004':
            published = read(PREVIOUS_EVIDENCE/(key+'.json'))['twist_test']
            assert published['picked']==selected and published['whole_mesh']==full
            assert published['selected_trial']==candidate
        final = reference
        final_path = OUT/(key+'_final.obj')
        if candidate is not None and CLIP=='004':
            object_path = PREVIOUS/(key+'_twist_wilor.obj')
            assert sha(object_path)==selection['obj_sha256']==published['obj_sha256']
            final,faces = src.load_obj(object_path)
            assert np.array_equal(faces,topology)
            shutil.copyfile(object_path,final_path)
        elif candidate is not None:
            final_pose = np.load(OUT/(key+'_selected_hand.npy'))
            updated,_ = src.mesh(layer,final_pose,pack)
            cone.KEY = key
            if not final_path.exists():
                cone.save_obj(final_path,updated,topology)
            final,faces = src.load_obj(final_path)
            assert np.array_equal(faces,topology) and np.max(np.abs(final-updated))<1e-8
        else:
            shutil.copyfile(base_path,final_path)
            assert sha(final_path)==original_obj['sha256']
        assert full_counts(final,topology,parts)==full
        photos = []
        for eye,digest in zip(SIDES,receipts['cases'][key]['images']):
            image_path = gate.OUT/'images'/f'{key}_{eye}.png'
            assert sha(image_path)==digest
            photos.append(cv2.imread(str(image_path)))
        caption = 'Early hinge + WiLoR' if candidate is not None else 'D v3 fallback'
        root = mat(body[21])@mat(pack['global0'])
        rendered = cone.base.render(key,{'D v3 + WiLoR':reference,caption:final},
                                    topology,root,labels,views,photos,cameras,grids)
        for suffix in ('mesh','obj'):
            name = key+'_'+suffix+'.jpg'
            digest = rendered['mesh_projection' if suffix=='mesh' else 'full_render']['sha256']
            image = OUT/'assets'/name
            assert sha(image)==digest
            shutil.copyfile(image,RUN/'assets'/name)
        full_image=cv2.imread(str(OUT/'assets'/(key+'_obj.jpg')))
        assert full_image is not None
        overview.append(cv2.resize(full_image,None,fx=.55,fy=.55,interpolation=cv2.INTER_AREA))
        result = dict(adopted=candidate is not None,selected=selected,final=final_metrics,
                      baseline=selection['hand_base'],whole_mesh=full,
                      baseline_whole_mesh=selection['whole_mesh_base'],
                      candidates=len(selection['trials']),eligible=sum(t['passes'] for t in selection['trials']),
                      hand_observations={s: hand_samples[key][s]['status'] for s in SIDES},
                      palm_change_deg=selection.get('palm_change_deg',{}),
                      rendered=rendered,obj_sha256=sha(final_path))
        if candidate:
            result['candidate'] = dict(start=candidate['start'], target_twist=candidate['target_twist'],
                                       max_pose_center_change_mm=candidate['center_delta_mm'])
        if CLIP=='003':
            control = read(OUT/(key+'_control_forearm.json'))
            check = control['selected']
            result['control'] = dict(selected=check,candidates=len(control['trials']),eligible=sum(t['passes'] for t in control['trials']),
                                     final=control['hand_base'] if check is None else control['trials'][check]['hand'])
        results[key] = result
        print(key,caption,final_metrics['count'],flush=True)
    sheet = np.vstack([np.hstack(overview[i:i+2]) for i in range(0,10,2)])
    mosaic = RUN/'assets'/f'video{CLIP}_overview.jpg'
    assert cv2.imwrite(str(mosaic),sheet,[cv2.IMWRITE_JPEG_QUALITY,92])
    variants = ['baseline','final']+(['control'] if CLIP=='003' else [])
    metrics = {m:aggregate([c['control']['final'] if m=='control' else c[m] for c in results.values()]) for m in variants}
    evidence = dict(clip=CLIP,summary=metrics,cases=results,sources=sources,
                    overview=dict(file=mosaic.name,sha256=sha(mosaic)),exit_status=0)
    if CLIP=='003':
        evidence['fit'] = read(OUT/'fit.json')
    else:
        before = read(PREVIOUS_EVIDENCE/'summary.json')['twist_aggregate']
        for mode,prev in [('baseline','original'),('final','final')]:
            assert all(abs(metrics[mode][k]-value)<1e-10 for k,value in before[prev].items())
    write(RUN/'evidence'/f'video{CLIP}.json',evidence)


if __name__=='__main__':
    main()
