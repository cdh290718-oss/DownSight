"""Compare the new torso direction loss with same-frame archived v3 outcomes."""
from importlib.util import module_from_spec, spec_from_file_location

import numpy as np
import torch

from torso_direction import AXES, OUT, POINTS, RUN, SHARDS, directions, prev, previous, read, sha, write

spec = spec_from_file_location('midshoulder_metrics',previous.RUN/'evaluate.py')
metrics = module_from_spec(spec)
spec.loader.exec_module(metrics)
TORSO_NATIVE = [16,17,1,2]
BODIES = ('baseline','direction')


def angle(left, right):
    if left is None or right is None:
        return None
    return float(np.rad2deg(np.arccos(np.clip(left@right,-1,1))))


def xyz_axes(points):
    return directions(torch.as_tensor(points,dtype=torch.float64)).numpy()


def reprojection(full, row, cameras, adapters):
    torso = np.array([p['name'] in POINTS for p in row['points']])
    body = full[[p['native_index'] for p in row['points']]]
    by_view = {}
    for i, (eye, camera, adapter) in enumerate(zip(('left','right'),cameras,adapters)):
        transform = np.asarray(row['inputs']['views'][eye]['camera']['left_to_view'])
        pos = body @ transform[:3,:3].T + transform[:3,3]
        projection = camera.world2camera(pos)
        observed = np.array([p['xy'][i] for p in row['points']])
        valid = np.array([p['valid'][i] for p in row['points']])
        squared = np.sum(((projection-observed)/adapter['scale'])**2,axis=1)
        by_view[eye] = {
            group:dict(sq=float(squared[mask].sum()), n=int(mask.sum()))
            for group,mask in [('body',valid),('torso',valid&torso)]}
    return by_view


def archive(folder):
    choice = read(folder/'selection.json')
    assert choice['exit_status']==0 and sha(folder/'selected.npz')==choice['selected_sha256']
    with np.load(folder/'selected.npz') as stored:
        pack = dict(stored)
    return choice, pack


def main():
    torch.set_num_threads(1)
    receipt = read(RUN/'evidence/inputs.json')
    assert sha(previous.TRUTH)==receipt['truth']
    assert sha(previous.RUN/'evidence/inputs.json')==receipt['previous_input_sha256']
    truth = read(previous.TRUTH)
    observations = read(prev.base.OUT/'prepared.json')['items']
    assert sha(prev.base.OUT/'prepared.json')==read(previous.RUN/'evidence/inputs.json')['archive_prepared']
    heads = {r['pair']:np.array(r['head_position']) for r in observations if r['condition']=='rw20000'}
    published_path = previous.RUN/'evidence/results.json'
    published = {r['pair']:r['scores'] for r in read(published_path)['rows']}
    model, camera = prev.ref.common.setup_model()
    layer = model.layer['neutral']
    paths = prev.ref.camera_files()
    assert [sha(p) for p in paths]==receipt['camera_sha256']
    cams = [camera(p) for p in paths]
    adapters = [read(p)['input_adapter'] for p in paths]
    indices = [prev.ref.common.NATIVE_IDS.index(i) for i in TORSO_NATIVE]
    obs = prev.ref.common.OBS
    native = np.asarray(prev.ref.common.NATIVE_IDS)[obs]
    failures, records, execution = [], [], []
    for index in range(SHARDS):
        folder = OUT/str(index)
        for name, digest in receipt['shards'][index].items():
            assert sha(folder/f'{name}.json')==digest
        base_folder = previous.checked_folder(index)
        old, base_pose = archive(base_folder)
        new, direction_pose = archive(folder)
        old_fit = {r['pair']:r for r in old['rows'] if r['mode']=='stereo_mid'}
        new_fit = {r['pair']:r for r in new['rows']}
        fit = read(folder/'fit_complete.json')
        assert fit['exit_status']==0 and fit['steps']==20000
        execution.append(dict(shard=index,rows=len(new_fit),selection_sha256=sha(folder/'selection.json'),
                              baseline_selection_sha256=sha(base_folder/'selection.json'),
                              selected_sha256=new['selected_sha256'], fit_sha256=sha(folder/'budget_20000.npz'),
                              exit_status=0))
        for row in read(folder/'prepared.json')['items']:
            pair = row['pair']
            if new_fit[pair]['status']!='ok':
                failures.append(new_fit[pair])
                continue
            ref = np.asarray(truth[pair]['gt'])
            gt_ax = xyz_axes(ref[indices])
            valid = np.array(row['direction_valid'])
            measured = [d if enabled else None for d,enabled in zip(row['directions'],valid)]
            scores = {}
            for method,pack,which in [('baseline',base_pose,old_fit),('direction',direction_pose,new_fit)]:
                j = which[pair]['index']
                full = prev.ref.full_joints(pack,layer,j)
                score = metrics.pose_score(full,heads[pair],ref[obs],native)
                score['input_head_mm'] = published[pair]['stereo_mid']['input_head_mm']
                axes = xyz_axes(full[TORSO_NATIVE])
                score['angles_vs_stereo_deg'] = [angle(a,b) for a,b in zip(axes,measured)]
                score['angles_vs_official_deg'] = [angle(a,b) for a,b in zip(axes,gt_ax)]
                score['spine_deg'] = np.rad2deg(np.linalg.norm(pack['body_pose'][j][[2,5,8]],axis=1)).tolist()
                score['reprojection'] = reprojection(full,row,cams,adapters)
                scores[method] = score
            base = published[pair]['stereo_mid']
            for k in ('pa_mm','nonpa_mm','head_mm'):
                assert abs(scores['baseline'][k]-base[k])<.0001
            input_angles = [angle(a,b) for a,b in zip(gt_ax,measured)]
            records.append(dict(pair=pair,subject=truth[pair]['subject'],scores=scores,
                                stereo_vs_official_deg=input_angles,
                                selection=new_fit[pair]['choice'],checkpoint=new_fit[pair]['checkpoint']))
    assert len(records)+len(failures)==100
    summary = {}
    for method in BODIES:
        items = [r['scores'][method] for r in records]
        values = metrics.summarize(items)
        for key in ('angles_vs_stereo_deg','angles_vs_official_deg'):
            values[key] = [float(np.mean([v[key][j] for v in items if v[key][j] is not None])) for j in range(3)]
        spine = np.array([v['spine_deg'] for v in items])
        values['spine_deg'] = dict(mean=spine.mean(0).tolist(), p90=np.percentile(spine,90,axis=0).tolist())
        values['reprojection_rmse_px'] = {}
        for group in ('body','torso'):
            views = {}
            for eye in ('left','right'):
                entries = [v['reprojection'][eye][group] for v in items]
                views[eye] = dict(sq=sum(v['sq'] for v in entries),n=sum(v['n'] for v in entries))
            values['reprojection_rmse_px'][group] = {
                **{eye:float(np.sqrt(v['sq']/v['n'])) for eye,v in views.items()},
                'both':float(np.sqrt(sum(v['sq'] for v in views.values())/sum(v['n'] for v in views.values())))}
        summary[method] = values
    observed = [float(np.mean([r['stereo_vs_official_deg'][i] for r in records
                               if r['stereo_vs_official_deg'][i] is not None])) for i in range(3)]
    lower_body = {}
    lower = np.isin(native, [1,2,4,5,7,8])
    for method in BODIES:
        joints = np.array([r['scores'][method]['joint_errors_mm'] for r in records])
        lower_body[method] = float(np.sqrt(np.mean(joints[:,lower]**2)))
    delta = {}
    for key in ('pa_mm','nonpa_mm'):
        d = np.array([r['scores']['direction'][key]-r['scores']['baseline'][key] for r in records])
        delta[key] = dict(mean_change_mm=float(d.mean()),improved=int((d<0).sum()))
    write(RUN/'evidence/results.json',dict(rows=records, failures=failures, summary=summary, axes=AXES,
          direction_valid_counts={axis:sum(r['directions'][axis] for r in receipt['validity']) for axis in AXES},
          stereo_vs_official_deg=observed, lower_body_rmse_mm=lower_body,
          differences=delta, execution=execution, baseline_sha256=sha(published_path),exit_status=0))
    for key, data in summary.items():
        print(key, data)
    print('paired',delta)


if __name__=='__main__':
    main()
