"""Score paired joint errors and local mesh fold angles after spine refinement."""
from importlib.util import module_from_spec, spec_from_file_location

import numpy as np
import torch

from spine_smooth import (CHEST_WEIGHT, LR, METHODS, OUT, RUN, SCALE_DEG, SHARDS, SPINE,
                          STEPS, load_source, prev, previous, read, sha, spine_terms, write)
from geometry import rotation

spec = spec_from_file_location('direction_metrics',RUN.parent/'2026-11-29_rw100_v3_torso_direction/score_direction.py')
metrics = module_from_spec(spec)
spec.loader.exec_module(metrics)
CONDITIONS = ('baseline',*METHODS)


def chest_edges(layer, faces):
    rest = layer.v_template.detach().numpy()
    center = (layer.J_regressor@layer.v_template).detach().numpy()[9]
    patch = ((abs(rest[:,0]-center[0])<.11)&(abs(rest[:,1]-center[1])<.065)&
             (rest[:,2]>center[2]+.055))
    triangles = faces[patch[faces].all(1)]
    neighbours = {}
    for idx, face in enumerate(triangles):
        for a,b in zip(face,np.roll(face,-1)):
            neighbours.setdefault(tuple(sorted((a,b))), []).append(idx)
    adjacent = np.array([v for v in neighbours.values() if len(v)==2])
    assert len(adjacent)>20
    return triangles, adjacent


def mesh_folds(vertices, triangles, neighbours):
    verts = vertices[:,triangles]
    normals = np.cross(verts[:,:,1]-verts[:,:,0],verts[:,:,2]-verts[:,:,0])
    size = np.linalg.norm(normals,axis=-1)
    assert (size>1e-9).all()
    normals /= size[...,None]
    cosine = (normals[:,neighbours[:,0]]*normals[:,neighbours[:,1]]).sum(-1)
    return np.rad2deg(np.arccos(cosine.clip(-1,1)))


def reconstruct(layer, body, params):
    n = len(body)
    fixed = {k:torch.zeros(n,ncols) for k,ncols in [('left_hand_pose',45),('right_hand_pose',45),
             ('jaw_pose',3),('leye_pose',3),('reye_pose',3),('expression',10)]}
    with torch.no_grad():
        mesh = layer(body_pose=torch.from_numpy(body.reshape(n,-1)).float(),betas=torch.from_numpy(params['betas']).float(),
                     global_orient=torch.from_numpy(params['global0']).float(),**fixed)
        pivot = mesh.joints[:,:1]
        delta = rotation(torch.from_numpy(params['delta']).float()).transpose(1,2)
        translation = torch.from_numpy(params['translation']).float()[:,None]
        joints = (mesh.joints-pivot)@delta+pivot+translation
        return joints.numpy(),mesh.vertices.numpy()


def summarize(scores):
    out = {k:float(np.mean([s[k] for s in scores])) for k in
           ('pa_mm','nonpa_mm','head_mm','max_flexion_deg','max_spine_rotation_deg',
            'adjacent_flexion_difference_deg','front_chest_fold_p90_deg','net_chest_angle_deg')}
    out['spine_mean_deg'] = np.mean([s['spine_deg'] for s in scores],axis=0).tolist()
    out['spine_p90_deg'] = np.percentile([s['spine_deg'] for s in scores],90,axis=0).tolist()
    out['rmse_mm'] = float(np.sqrt(np.mean(np.asarray([s['joint_errors_mm'] for s in scores])**2)))
    out['reprojection_px'] = {}
    for g in ('body','torso'):
        obs = [v[g] for s in scores for v in s['reprojection'].values()]
        out['reprojection_px'][g] = float(np.sqrt(sum(v['sq'] for v in obs)/sum(v['n'] for v in obs)))
    return out


def main():
    torch.set_num_threads(1)
    receipt = read(previous.RUN/'evidence/inputs.json')
    assert sha(previous.TRUTH)==receipt['truth']
    prepared = prev.base.OUT/'prepared.json'
    assert sha(prepared)==receipt['archive_prepared']
    truth = read(previous.TRUTH)
    head = {r['pair']:np.array(r['head_position']) for r in read(prepared)['items'] if r['condition']=='rw20000'}
    prior = previous.RUN/'evidence/results.json'
    baselines = {r['pair']:r['scores']['stereo_mid'] for r in read(prior)['rows']}
    model, camera = prev.ref.common.setup_model()
    layer = model.layer['neutral']
    triangles, neighbours = chest_edges(layer,np.asarray(model.face))
    obs = prev.ref.common.OBS
    native = np.asarray(prev.ref.common.NATIVE_IDS)[obs]
    cameras = [camera(p) for p in prev.ref.camera_files()]
    adapters = [read(p)['input_adapter'] for p in prev.ref.camera_files()]
    assert [sha(p) for p in prev.ref.camera_files()]==receipt['cameras']
    rows, execution = [], []
    for index in range(SHARDS):
        source, prepared_rows, params = load_source(index)
        folder = OUT/str(index)
        fit = read(folder/'fit.json')
        assert fit['steps']==STEPS and fit['exit_status']==0
        assert fit['baseline_parameters_sha256']==sha(source/'selected.npz')
        assert fit['selected_sha256']==sha(folder/'spine_poses.npz')
        assert fit['pairs']==[r['pair'] for r in prepared_rows]
        execution.append(fit)
        with np.load(folder/'spine_poses.npz') as archive:
            poses = dict(archive)
        assert np.array_equal(poses['baseline'],params['body_pose'])
        batch = [dict(pair=r['pair'],subject=truth[r['pair']]['subject'],scores={}) for r in prepared_rows]
        _, chest_baseline = spine_terms(torch.from_numpy(poses['baseline'][:,SPINE]).float())
        for method in CONDITIONS:
            assert np.array_equal(np.delete(poses[method],SPINE,axis=1),
                                  np.delete(poses['baseline'],SPINE,axis=1))
            joints,verts = reconstruct(layer,poses[method],params)
            folds = np.percentile(mesh_folds(verts,triangles,neighbours),90,axis=1)
            flexion,chest = spine_terms(torch.from_numpy(poses[method][:,SPINE]).float())
            rot_delta = chest@chest_baseline.transpose(1,2)
            cosine = (rot_delta.diagonal(dim1=1,dim2=2).sum(1)-1)/2
            chest_angles = np.rad2deg(np.arccos(cosine.numpy().clip(-1,1)))
            if method=='baseline':
                chest_angles.fill(0.)
            angles = np.rad2deg(np.linalg.norm(poses[method][:,SPINE],axis=-1))
            flexion = np.rad2deg(flexion.numpy())
            for j,(entry,row) in enumerate(zip(batch,prepared_rows)):
                pair = entry['pair']
                gt = np.array(truth[pair]['gt'])[obs]
                score = metrics.metrics.pose_score(joints[j],head[pair],gt,native)
                if method=='baseline':
                    assert all(abs(score[k]-baselines[pair][k])<.001 for k in ('pa_mm','nonpa_mm','head_mm'))
                entry['scores'][method] = dict(score,spine_deg=angles[j].tolist(),flexion_deg=flexion[j].tolist(),
                    max_flexion_deg=float(abs(flexion[j]).max()),max_spine_rotation_deg=float(angles[j].max()),
                    adjacent_flexion_difference_deg=float(abs(np.diff(flexion[j])).mean()),
                    net_chest_angle_deg=float(chest_angles[j]),front_chest_fold_p90_deg=float(folds[j]),
                    reprojection=metrics.reprojection(joints[j],row,cameras,adapters))
        rows.extend(batch)
    assert len(rows)==100 and len({r['pair'] for r in rows})==100
    summary = {k:summarize([r['scores'][k] for r in rows]) for k in CONDITIONS}
    compared = {mode:{key:sum(r['scores'][mode][key]<r['scores']['baseline'][key] for r in rows)
                      for key in ('pa_mm','nonpa_mm','front_chest_fold_p90_deg')} for mode in METHODS}
    largest_folds = sorted(rows,key=lambda r:(-r['scores']['baseline']['front_chest_fold_p90_deg'],r['pair']))[:25]
    largest_fold_summary = {
        method:float(np.mean([r['scores'][method]['front_chest_fold_p90_deg'] for r in largest_folds]))
        for method in CONDITIONS}
    write(RUN/'evidence/results.json',dict(pairs=len(rows),rows=sorted(rows,key=lambda r:r['pair']),summary=summary,
          improved_frame_counts=compared, chest_internal_edges=len(neighbours),
          highest_baseline_fold_quartile=dict(pairs=[r['pair'] for r in largest_folds],mean_p90_deg=largest_fold_summary),
          protocol=dict(steps=STEPS,learning_rate=LR,scale_deg=SCALE_DEG,chest_weight=CHEST_WEIGHT,smoothing_weights=METHODS),
          sources=dict(truth_sha256=receipt['truth'],input_sha256=sha(previous.RUN/'evidence/inputs.json'),
                       baseline_sha256=sha(prior)),execution=execution,exit_status=0))
    for method, s in summary.items():
        print(method,s)


if __name__=='__main__':
    main()
