"""Golden D v7 from calibrated stereo detections to v3 body parameters."""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from egosmplx_pipeline.golden_d_views import write_floor_views

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
sys.path.insert(0, str(RUN.parent / '2026-11-29_v3_midshoulder_head100'))
import midshoulder as archived

prev, search, wrist = archived.prev, archived.search, archived.wrist
read, write, sha = archived.read, archived.write, archived.sha
SIDES = ('left', 'right')
PROTOCOL = ROOT/'runs/2026-11-19_rw_frozen200_free12/evidence/settings.json'
MANIFEST = ROOT/'configs/golden_d.2d-v7.json'


def prepare_row(item, cams, rest):
    pair = item['pair']
    transform = np.asarray(item['left_to_right'], dtype=float)
    if transform.shape != (4,4) or not np.isfinite(transform).all():
        raise ValueError(f'{pair}: left_to_right must be a finite 4×4 matrix')
    if not np.allclose(transform[3], [0,0,0,1]):
        raise ValueError(f'{pair}: invalid left_to_right homogeneous transform')
    rotation = transform[:3,:3]
    if not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(rotation),1.):
        raise ValueError(f'{pair}: the calibrated rotation must be in SO(3)')
    lookup = {point['name']:point for point in item['points']}
    common = prev.ref.common
    names = [common.NAMES[j] for j in common.OBS]
    if len(item['points'])!=len(names) or set(lookup)!=set(names):
        raise ValueError(f'{pair}: expected one observation for each of the 12 body joints')
    points = []
    for j, name in zip(common.OBS,names):
        observation = lookup[name]
        xy = np.asarray(observation['xy'], dtype=float)
        valid = observation['valid']
        if xy.shape!=(2,2) or not np.isfinite(xy).all() or len(valid)!=2 or any(type(k) is not bool for k in valid):
            raise ValueError(f'{pair}/{name}: expected two finite points and two boolean masks')
        suffix = name.split('_',1)[1]
        group = {'Shoulder':'shoulder','Wrist':'wrist'}.get(suffix,'body')
        points.append(dict(name=name, native_index=common.NATIVE_IDS[j], index=common.MODEL_IDS[j],
                           group=group, xy=xy.tolist(), valid=valid, accepted=False))
    views = {eye:dict(camera=dict(left_to_view=t.tolist()))
             for eye,t in zip(SIDES,(np.eye(4),transform))}
    row = dict(pair=pair,condition='baseline',inputs=dict(views=views),points=points)
    try:
        shoulders = [archived.solver.stereo_joint(row,name,cams) for name in ('L_Shoulder','R_Shoulder')]
    except AssertionError as exc:
        raise ValueError(f'{pair}: both shoulders need valid, stable, positive-depth stereo observations') from exc
    seed, reason = prev.base.trial.body_seed(row,cams)
    if reason:
        seed = prev.base.shoulder_hip_recovery(row,cams,rest)
    midpoint = np.mean(shoulders,axis=0)
    offset = rest[15]-rest[[16,17]].mean(0)
    head = midpoint+seed@offset
    row.update(head_position=head.tolist(), initial_body_rotation=seed.tolist())
    return row, reason


def select(rows, path, model, camera, camera_paths, images_by_pair, cfg):
    fit = read(path/'fit_complete.json')
    assert fit['exit_status']==0 and fit['steps']==20000
    assert fit['ids']==[[r['pair'],'baseline','2d'] for r in rows]
    with np.load(path/'budget_20000.npz') as archive:
        pack = dict(archive)
    adapters = [read(p)['input_adapter'] for p in camera_paths]
    poses, report = [], []
    with torch.no_grad():
        for i,row in enumerate(rows):
            pair = row['pair']
            step = int(pack['selected_step'][i])
            if step < 0:
                report.append(dict(pair=pair,status='no feasible checkpoint',checkpoint=step))
                continue
            arms = wrist.frame_candidates(row,pack,i,model,camera,images_by_pair[pair],adapters,cfg)
            base = {name:pack[name][i] for name in search.FIELDS}
            start = {k:v.copy() for k,v in base.items()}
            for (shoulder, elbow, _), candidates in zip(wrist.ARMS,arms):
                start['body_pose'][[shoulder-1,elbow-1]] = min(candidates,key=lambda r:r['loss'])['pose']
            options, probes = search.frame(row,start,base,model,camera,cfg)
            assert abs(options[0]['loss']-pack['loss'][i])<2e-6
            result = min(options,key=lambda r:r['loss'])
            report.append(dict(pair=pair,status='ok',index=len(poses),choice=result['name'],
                               checkpoint=step,loss=result['loss'],probes=probes))
            poses.append({name:result.get(name,base[name]) for name in search.FIELDS})
    if poses:
        with (path/'selected.npz').open('xb') as output:
            np.savez_compressed(output,**{k:np.stack([p[k] for p in poses]) for k in search.FIELDS})
    return report


def render_selected(output, model, status):
    """Render the committed selection with the same SMPL-X inputs as v7 scoring."""
    selected = [row for row in status if row['status'] == 'ok']
    if not selected:
        return
    folder = output/'floor_views'
    folder.mkdir()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face, np.int32)
    fixed = {key: torch.zeros(1, size) for key, size in [
        ('left_hand_pose', 45), ('right_hand_pose', 45), ('jaw_pose', 3),
        ('leye_pose', 3), ('reye_pose', 3), ('expression', 10)]}
    display = {}
    with np.load(output/'selected.npz') as params, torch.no_grad():
        for row in selected:
            i = row['index']
            result = layer(**fixed, **{
                name: torch.as_tensor(params[key][i], dtype=torch.float32).reshape(1, -1)
                for name, key in [('global_orient', 'global0'), ('body_pose', 'body_pose'),
                                  ('betas', 'betas')]})
            delta = cv2.Rodrigues(params['delta'][i].reshape(3))[0]
            root = delta @ cv2.Rodrigues(params['global0'][i].reshape(3))[0]
            pivot = result.joints[0, 0].numpy()
            mesh = ((result.vertices[0].numpy() - pivot) @ delta.T +
                    pivot + params['translation'][i].reshape(3))
            path = folder/f'{i:06d}.jpg'
            write_floor_views(path, {'v7': mesh}, faces, root)
            display[row['pair']] = str(path.relative_to(output))
    write(output/'floor_views.json', display)


def run(inputs, output):
    data = read(inputs)
    def relative_to_input(path):
        return (inputs.parent/path).resolve()

    cameras = [relative_to_input(p) for p in data['cameras']]
    if len(cameras)!=2:
        raise ValueError('Expected left and right camera JSONs in that order')
    items = data['items']
    if not items or len({r['pair'] for r in items})!=len(items):
        raise ValueError('Expected at least one stereo pair and unique pair IDs')
    model,camera = prev.ref.common.setup_model()
    cams = [camera(p) for p in cameras]
    layer = model.layer['neutral']
    rest = (layer.J_regressor@layer.v_template).detach().numpy()
    rows, seeds, images_by_pair = [], [], {}
    for item in items:
        row,reason = prepare_row(item,cams,rest)
        image_paths = item['images']
        if len(image_paths)!=2:
            raise ValueError(f"{row['pair']}: expected left and right RGB images")
        images = [cv2.imread(str(relative_to_input(p))) for p in image_paths]
        if any(im is None for im in images):
            raise ValueError(f"{row['pair']}: stereo images could not be decoded")
        images_by_pair[row['pair']] = images
        rows.append(row)
        seeds.append(dict(pair=row['pair'], shoulder_hip_fallback=reason,
                          image_sha256=[sha(relative_to_input(p)) for p in image_paths]))
    output.mkdir(parents=True,exist_ok=False)
    cfg = dict(read(PROTOCOL),conditions=['baseline'])
    write(output/'prepared.json',dict(items=rows))
    write(output/'protocol.json',cfg)
    write(output/'inputs.json',dict(source_sha256=sha(inputs),camera_sha256=[sha(p) for p in cameras],
          source_protocol_sha256=sha(PROTOCOL),solver_input_sha256=sha(output/'prepared.json'),seeds=seeds))
    fit = prev.base.fit
    fit.camera_files = lambda:cameras
    fit.RUN = fit.OUT = output
    fit.Problem = prev.base.trial.TorsoOnly
    sys.argv = [__file__,'--threads','1']
    fit.main()
    status = select(rows,output,model,camera,cameras,images_by_pair,cfg)
    path = output/'selected.npz'
    code = 0 if all(r['status']=='ok' for r in status) else 2
    write(output/'selection.json',dict(method_id='golden-d-2d-v7', rows=status,
          selected_sha256=sha(path) if path.exists() else None, exit_status=code))
    render_selected(output, model, status)
    return code


def exclude_references(event, args):
    if event=='open' and args and isinstance(args[0],str):
        if Path(args[0]).name in {'reference.json','validation_truth.json','samples.npz'}:
            raise PermissionError('Evaluation references are excluded from v7 inference')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    sys.addaudithook(exclude_references)
    sys.exit(run(args.inputs.resolve(),args.output.resolve()))
