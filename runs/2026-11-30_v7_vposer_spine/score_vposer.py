"""Score a complete pretrained checkpoint run against v7 and the equal-budget refit."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import torch

from fit_vposer import RUN, SHARDS, SPINE, STEPS, load_source, prev, read, sha, spine_terms, write

spec = spec_from_file_location('spine_metrics', RUN.parent/'2026-11-29_rw100_v3_spine_smoothing/score_spine.py')
metrics = module_from_spec(spec)
spec.loader.exec_module(metrics)
METHODS = ('baseline','refit','vposer')
direction_metrics = metrics.metrics
pose_score = direction_metrics.metrics.pose_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path,help='Directory containing the eight pretrained-checkpoint shards')
    args = parser.parse_args()
    torch.set_num_threads(1)
    model,camera = prev.ref.common.setup_model()
    layer = model.layer['neutral']
    camera_paths = prev.ref.camera_files()
    cameras = [camera(p) for p in camera_paths]
    adapters = [read(p)['input_adapter'] for p in camera_paths]
    triangles, neighbours = metrics.chest_edges(layer,np.asarray(model.face))
    truth_path = prev.ref.SOURCE/'reference.json'
    baseline = RUN.parent/'2026-11-29_v3_midshoulder_head100/evidence'
    assert sha(truth_path)==read(baseline/'inputs.json')['truth']
    truth = read(truth_path)
    source_input = prev.base.OUT/'prepared.json'
    assert sha(source_input)==read(baseline/'inputs.json')['archive_prepared']
    heads = {r['pair']:np.asarray(r['head_position']) for r in read(source_input)['items'] if r['condition']=='rw20000'}
    baseline_scores = {r['pair']:r['scores']['stereo_mid'] for r in read(baseline/'results.json')['rows']}
    obs = prev.ref.common.OBS
    native = np.asarray(prev.ref.common.NATIVE_IDS)[obs]
    output_rows, checkpoints = [], set()
    for i in range(SHARDS):
        folder = args.output/str(i)
        execution = read(folder/'execution.json')
        assert not execution['smoke_only'] and execution['checkpoint_sha256']
        assert execution['steps']==STEPS and execution['exit_status']==0 and execution['shard']==i
        checkpoints.add((execution['checkpoint_sha256'],execution['config_sha256']))
        source, rows, params = load_source(i)
        assert sha(source/'selected.npz')==execution['baseline_sha256']
        path = folder/'body_poses.npz'
        assert sha(path)==execution['parameters_sha256'] and len(rows)==execution['rows']
        with np.load(path) as saved:
            poses = dict(saved)
        assert np.array_equal(poses['baseline'],params['body_pose'])
        _, chest_base = spine_terms(torch.from_numpy(poses['baseline'][:,SPINE]).float())
        batch = [dict(pair=r['pair'],scores={}) for r in rows]
        for method in METHODS:
            joints,vertices = metrics.reconstruct(layer,poses[method],params)
            folds = np.percentile(metrics.mesh_folds(vertices,triangles,neighbours),90,axis=1)
            flexion,chest = spine_terms(torch.from_numpy(poses[method][:,SPINE]).float())
            chest_change = chest @ chest_base.transpose(1,2)
            cosine = (chest_change.diagonal(dim1=1,dim2=2).sum(1)-1)/2
            shift = np.rad2deg(np.arccos(cosine.numpy().clip(-1,1)))
            flexion_deg = np.rad2deg(flexion.numpy())
            spine_deg = np.rad2deg(np.linalg.norm(poses[method][:,SPINE],axis=-1))
            for n,row in enumerate(rows):
                pair = row['pair']
                official = np.array(truth[pair]['gt'])
                target = official[obs]
                score = pose_score(joints[n],heads[pair],target,native)
                if method=='baseline':
                    assert abs(score['nonpa_mm']-baseline_scores[pair]['nonpa_mm'])<.001
                scores = dict(score,spine_deg=spine_deg[n].tolist(),max_spine_rotation_deg=float(spine_deg[n].max()),
                    max_flexion_deg=float(abs(flexion_deg[n]).max()),
                    adjacent_flexion_difference_deg=float(abs(np.diff(flexion_deg[n])).mean()),
                    net_chest_angle_deg=float(shift[n]) if method!='baseline' else 0.,
                    front_chest_fold_p90_deg=float(folds[n]),
                    reprojection=direction_metrics.reprojection(joints[n],row,cameras,adapters))
                directions = direction_metrics.xyz_axes(joints[n][[16,17,1,2]])
                official_indices = [prev.ref.common.NATIVE_IDS.index(j) for j in [16,17,1,2]]
                truth_axes = direction_metrics.xyz_axes(official[official_indices])
                scores['shoulder_hip_direction_errors_deg'] = [
                    direction_metrics.angle(a,b) for a,b in zip(directions,truth_axes)]
                batch[n]['scores'][method] = scores
        output_rows.extend(batch)
    assert len(output_rows)==len({r['pair'] for r in output_rows})==100
    assert len(checkpoints)==1
    checkpoint,config = checkpoints.pop()
    summary = {}
    for method in METHODS:
        scores = [r['scores'][method] for r in output_rows]
        summary[method] = dict(metrics.summarize(scores),shoulder_hip_direction_errors_deg=np.mean(
                               [s['shoulder_hip_direction_errors_deg'] for s in scores],axis=0).tolist())
    write(args.output/'comparison.json',dict(rows=output_rows,summary=summary,checkpoint_sha256=checkpoint,
          config_sha256=config,root_parameters_frozen=True,exit_status=0))
    print(summary)


if __name__=='__main__':
    main()
