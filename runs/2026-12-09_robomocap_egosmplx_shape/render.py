"""Render the same RoboMoCap track with default, predicted and official shape."""
from hashlib import sha256
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from egosmplx_pipeline.io import read, sha, write

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'runs/2026-12-09_robomocap_silhouette_diagnosis'))
from audit_robo import ARCHIVE, WORK, close_to_floor, floor, official_reference, presentation_track
from audit_robo import prominence, ref, src, torso, wrist_width

OUT = ROOT/'outputs/robomocap_egosmplx_shape_20261209'


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    floor.SCALE = 225
    prediction = read(OUT/'betas.json')
    beta_pred = np.asarray(prediction['median'],dtype=np.float32)
    diagnosis = read(ROOT/'runs/2026-12-09_robomocap_silhouette_diagnosis/evidence/diagnosis.json')
    rows = read(WORK/'comparison.json')['rows']
    keys = [p['pair'] for p in read(WORK/'window.json')['pairs']]
    assert keys == [r['pair'] for r in prediction['rows']]
    assert len(rows) == prediction['frames'] == 90
    assert np.array_equal(beta_pred,np.median([r['betas'] for r in prediction['rows']],axis=0).astype(np.float32))
    track = WORK/'smoothing_20261209/verified_poses.npz'
    assert sha(track) == diagnosis['input_sha256']
    with np.load(track,allow_pickle=False) as data:
        pose, base, beta, times, frames, delta, digests = [data[key] for key in
            ('pose','global0','betas','times','frames','heading_delta','pose_sha256')]
    assert not np.any(beta)
    assert digests.tolist() == [sha256(p.tobytes()).hexdigest() for p in pose]
    assert digests.tolist() == [row['pose_sha256'] for row in rows]
    assert frames.tolist() == [row['frame'] for row in rows]
    ticks = np.rint((times-times[0])*60000).astype(np.int64)
    archived = read(ARCHIVE/'chest_evidence.json')
    assert ticks.tolist() == archived['timing_ticks']
    assert sha(ROOT/archived['video']['path']) == archived['video']['sha256']
    end = archived['video']['stream']['duration_ts']

    model,_ = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face,np.int32)
    rest = (layer.J_regressor@layer.v_template).numpy()
    parents = layer.parents.numpy()
    patches = np.asarray(read(floor.PATCHES)['neutral_sole_vertex_patches'])
    regions = torso.chest_abdomen(layer.v_template.numpy(),rest)
    weights = layer.lbs_weights.numpy()
    forearms = [faces[weights[faces][:,:,[18+i,20+i]].sum(axis=2).mean(axis=1)>=.65] for i in range(2)]
    roots = ref.model_rot(pose[:,21])@ref.model_rot(base)
    headings = ref.model_rot(delta)@ref.model_rot(base)
    stages = presentation_track(layer,pose,roots,headings,beta[0],ticks/60000,patches,rest,parents)
    final, display_roots, target, _, _, fixed = stages[5:]
    assert int(frames[fixed]) == archived['standing_reference_frame']
    actor, actor_beta, _, _, _, _, _, _, official_meta = official_reference(rows,frames)
    official_meta['purpose'] = 'diagnostic comparison after EgoSMPLX prediction'
    assert np.array_equal(actor.faces,faces)
    means = layer.pose_mean.numpy().reshape(-1,3)[25:]
    root_vec = ref.rotvec(display_roots)
    groups = ('default','egosmplx','official')
    config = dict(zip(groups, ((layer,beta[0]),(layer,beta_pred),(actor,actor_beta))))
    titles = dict(default='Default shape', egosmplx='EgoSMPLX shape', official='Official shape')
    streams = {'egosmplx':[], 'compare':[]}
    for folder in streams:
        (OUT/folder).mkdir(exist_ok=True)
    all_details = []
    stills = set()
    for i,key in enumerate(keys):
        rotation = torso.fk(ref.model_rot(final[i,:21]),display_roots[i],rest,parents)[0]
        payload = dict(frame=int(frames[i]), seconds=int(ticks[i])/60000)
        side_panels = []
        for group,(body_model,coefficients) in config.items():
            p = final[i].copy()
            if group == 'official':
                p[23:] += means  # Keep effective finger rotations on the flat-mean reference.
            vertices,joints = src.mesh(body_model,p,dict(global0=root_vec[i],betas=coefficients))
            display = close_to_floor(vertices,patches,target)
            payload[group] = dict(torso_front_mm=prominence(vertices,joints,rotation,regions),
                                  height_mm=float(1000*np.ptp(display[:,1])),
                                  wrist_min_mm=wrist_width(vertices,joints,forearms))
            title = 'Standing gesture' if group == 'default' else titles[group]
            panel = torso.render_panel(display,faces,patches,title)
            if group == 'default':
                okay,jpg = cv2.imencode('.jpg',panel,[cv2.IMWRITE_JPEG_QUALITY,94])
                assert okay and jpg.tobytes() == (ARCHIVE/'frames'/f'{key}.jpg').read_bytes()
                side = panel[:,floor.W:].copy()
                side[:34] = 42
                cv2.putText(side,titles[group]+' / Side',(15,23),cv2.FONT_HERSHEY_SIMPLEX,.55,(246,)*3,1,cv2.LINE_AA)
            else:
                side = panel[:,floor.W:]
            side_panels.append(side)
            if group == 'egosmplx':
                save = OUT/group/f'{key}.jpg'
                assert cv2.imwrite(str(save),panel,[cv2.IMWRITE_JPEG_QUALITY,94])
                streams[group].append(save)
        stitched = np.hstack(side_panels)
        save = OUT/'compare'/f'{key}.jpg'
        assert cv2.imwrite(str(save),stitched,[cv2.IMWRITE_JPEG_QUALITY,94])
        streams['compare'].append(save)
        if i in (fixed,67):
            still = OUT/f'{key}_shape_comparison.jpg'
            assert cv2.imwrite(str(still),stitched,[cv2.IMWRITE_JPEG_QUALITY,94])
            stills.add(str(still.relative_to(ROOT)))
        all_details.append(payload)

    encoder = torso.module('shape_comparison_encoder',ROOT/'runs/2026-12-02_video003_v8h_temporal/encode.py')
    encoder.OUT = OUT
    ffdir = Path(read(ROOT/'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    exported = {}
    for group,name,width in (('egosmplx','robomocap_egosmplx_shape_front_side',860),
                             ('compare','robomocap_shape_comparison_side',1290)):
        result = encoder.encode(ffdir,name,streams[group],ticks,end)
        assert (result['stream']['width'],result['stream']['height']) == (width,582)
        exported[group] = result
    stage = {s:np.asarray([a[s]['torso_front_mm'] for a in all_details]) for s in groups}
    differences = {s:np.median(stage[s]-stage['default'],axis=0).tolist() for s in ('egosmplx','official')}
    wrist = {s:np.asarray([a[s]['wrist_min_mm'] for a in all_details]) for s in groups}
    report = dict(frames=len(frames), seconds=end/60000, predicted_beta=beta_pred.tolist(),
        original_jpeg_matches=len(frames), same_motion_parameters=True, reference=official_meta,
        torso_front_median_mm={s:np.median(stage[s],axis=0).tolist() for s in groups},
        torso_front_paired_delta_vs_default_mm=differences,
        torso_front_residual_to_official_shape_mm={s:np.median(stage[s]-stage['official'],axis=0).tolist()
                                                  for s in ('default','egosmplx')},
        rendered_height_median_mm={s:float(np.median([a[s]['height_mm'] for a in all_details])) for s in groups},
        wrist_min_median_mm={s:np.median(wrist[s],axis=0).tolist() for s in groups},
        v10h_track_sha256=sha(track), prediction_receipt_sha256=sha(OUT/'betas.json'),
        videos=exported, stills=sorted(stills), exit_status=0)
    write(OUT/'comparison.json',report)
    write(OUT/'shape_measurements.json',all_details)
    print('Verified both videos on the archived timeline.',flush=True)


if __name__ == '__main__':
    main()
