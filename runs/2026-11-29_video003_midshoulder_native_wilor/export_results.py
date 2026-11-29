"""Attach the selected native WiLoR hand rotations and verify the exported meshes."""
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT/'outputs/video003_midshoulder_native_wilor_20261129'
sys.path.insert(0, str(RUN.parent/'2026-11-25_realvideo4_dv3'))
from solve import SIDES, cameras, read, sha, v3, write
from render_result import DARK, free_render, load_obj, text
sys.path.insert(0, str(RUN.parent/'2026-11-27_hand_pose_transfer'))
from transfer import DIGITS, JOINT_NAMES, mat, mesh, palm_basis, rv

HAND_JOINTS = np.array([[JOINT_NAMES.index(side+'_'+name) for name in
                         ['wrist'] + [d+k for d in DIGITS for k in ('1','2','3','')]]
                        for side in SIDES])


def attach(body, layer, means, rest, transforms, hand_receipts, key, world):
    final = body.copy()
    hands = {}
    for i, side in enumerate(SIDES):
        candidates = {eye:hand_receipts[f'{key}_{eye}']['hands'][side] for eye in SIDES
                      if side in hand_receipts[f'{key}_{eye}']['hands']}
        if not candidates:
            hands[side] = dict(source='D v3', reason='no WiLoR detection')
            continue
        eye = max(candidates, key=lambda e:candidates[e]['confidence'])
        src = candidates[eye]
        view = SIDES.index(eye)
        location = OUT/'hands'/f'{key}_{eye}_{side}.npz'
        assert sha(location) == src['sha256']
        mirror = np.diag([-1,1,1]) if side == 'left' else np.eye(3)
        finger = slice(i*15, (i+1)*15)
        with np.load(location) as data:
            basis = palm_basis(rest[HAND_JOINTS[i]]) @ palm_basis(data['rest']).T
            global_orientation = data['global_orient'].reshape(3,3)
            target = transforms[view][:3,:3].T @ mirror @ global_orientation @ mirror @ basis.T
            local = basis @ mirror @ data['hand_pose'] @ mirror @ basis.T
        parent_rotation = world[int(layer.parents[20+i])]
        final[19+i] = rv(parent_rotation.T @ target)
        final[23+finger.start:23+finger.stop] = rv(local) - means[finger]
        actual = parent_rotation @ mat(final[19+i])
        wrist_rotation_error = float(np.max(np.abs(actual-target)))
        finger_rotation_error = float(np.max(np.abs(mat(final[23+finger.start:23+finger.stop]+means[finger])-local)))
        assert max(wrist_rotation_error, finger_rotation_error) < 1e-4
        hands[side] = dict(source=f'cam{view+3}', confidence=src['confidence'],
            candidates={str(SIDES.index(e)+3): c['confidence'] for e,c in candidates.items()},
            source_sha256=src['sha256'], wrist_rotation_error=wrist_rotation_error,
            finger_rotation_error=finger_rotation_error)
    assert np.array_equal(final[:19],body[:19]) and np.array_equal(final[21:23],body[21:23])
    return final, hands


def save_image(name, image):
    path = RUN/'assets'/f'{name}.jpg'
    assert cv2.imwrite(str(path),image,[cv2.IMWRITE_JPEG_QUALITY,93])
    return dict(sha256=sha(path), width=image.shape[1], height=image.shape[0])


def render_pair(vertices, faces, bases, labels):
    coords = [vertices @ basis for basis in bases]
    scale = min(min(315/np.ptp(q[:,0]),440/np.ptp(q[:,1])) for q in coords)
    panels = []
    for basis,label,q in zip(bases,labels,coords):
        center = (q.max(0)+q.min(0))*.5
        image = free_render(vertices,faces,basis,center,scale)
        image = cv2.copyMakeBorder(image,36,0,0,0,cv2.BORDER_CONSTANT,value=DARK)
        text(image,label,(14,25),.7)
        panels.append(image)
    return np.hstack(panels)


def score(row, joints, body_joints, camera_models, transforms):
    points = row['points']
    indices = [p['native_index'] for p in points]
    assert len(set(indices)) == 12
    details = {}
    for view,(cam,transform) in enumerate(zip(camera_models,transforms)):
        rotation, translation = transform[:3,:3], transform[:3,3]
        before = cam.world2camera(body_joints[indices].astype(float) @ rotation.T + translation)
        predicted = cam.world2camera(joints[indices].astype(float) @ rotation.T + translation)
        assert np.max(np.abs(before-predicted)) < .002
        detected = np.array([p['xy'][view] for p in points])
        mask = np.array([p['valid'][view] for p in points])
        squared = np.sum((predicted-detected)**2,axis=1)
        count = int(mask.sum())
        sum_sq = float(squared[mask].sum())
        details[f'cam{view+3}'] = dict(rmse_px=float(np.sqrt(sum_sq/count)), count=count,
            sum_squared_px=sum_sq, points=[dict(joint=p['name'], valid=bool(m), detection=d.tolist(),
               projection=u.tolist(), error_px=float(np.sqrt(s))) for p,m,d,u,s in
               zip(points,mask,detected,predicted,squared)])
    return details


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    folder = OUT/'fit/0'
    prep = read(RUN/'evidence/inputs.json')
    assert sha(folder/'prepared.json') == prep['shards']['0']
    assert sha(folder/'protocol.json') == prep['protocol_sha256']
    assert [sha(p) for p in cameras()] == prep['cameras']
    rows = read(folder/'prepared.json')['items']
    selection = read(folder/'selected.json')
    diagnostic = read(folder/'diagnostic_20000.json')
    fit = read(folder/'fit_complete.json')
    assert fit['steps'] == 20000 and fit['exit_status'] == 0
    hand_receipts = read(RUN/'evidence/hands.json')['views']
    model, camera = v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    camera_models = [camera(p) for p in cameras()]
    means = layer.pose_mean.detach().numpy().reshape(-1,3)[25:]
    faces = np.asarray(model.face,np.int32)
    labels = layer.lbs_weights.argmax(1).numpy()
    with np.load(folder/'selected.npz') as archive:
        poses = dict(archive)
    assert len(rows) == len(selection) == len(diagnostic['ids']) == 10
    assert not poses['betas'].any()
    neutral = np.zeros((53,3), dtype=poses['body_pose'].dtype)
    neutral[23:] = -means
    _, rest = mesh(layer,neutral,dict(betas=poses['betas'][0],global0=np.zeros(3)))
    assets, cases, objects, overview = {}, {}, [], []
    for n,(row, selected) in enumerate(zip(rows,selection)):
        key = row['pair']
        assert key == selected['pair'] == diagnostic['ids'][n][0]
        assert diagnostic['selected_feasible'][n] and 'failed' not in selected
        for i,eye in enumerate(SIDES):
            assert hand_receipts[f'{key}_{eye}']['image_sha256'] == prep['cases'][key]['images'][i]
        ix = selected['offset'] + 2
        params = {k:poses[k][ix] for k in ('betas','global0')}
        assert not params['betas'].any()
        body = np.vstack([poses[k][ix].reshape(-1,3) for k in ('body_pose','delta','translation')]
                         + [np.zeros((30,3), dtype=poses['body_pose'].dtype)])
        root = mat(body[21]) @ mat(params['global0'])
        world = [root]
        for j in range(1,22):
            world.append(world[int(layer.parents[j])] @ mat(body[j-1]))
        transforms = [np.asarray(row['inputs']['views'][eye]['camera']['left_to_view']) for eye in SIDES]
        final, hands = attach(body,layer,means,rest,transforms,hand_receipts,key,world)
        _, baseline_joints = mesh(layer,body,params)
        assert np.max(np.abs(baseline_joints[:22]-v3.ref.full_joints(poses,layer,ix)[:22])) < 1e-5
        vertices,joints = mesh(layer,final,params)
        drift = np.linalg.norm(baseline_joints[:22]-joints[:22],axis=1)*1000
        assert drift.max() < .001
        obj = OUT/'export'/f'{key}_cam3_m.obj'
        with obj.open('x') as f:
            f.write(f'# {key} Golden D v3 body, native WiLoR wrist and fingers, cam3 CV metres\n')
            np.savetxt(f,vertices,fmt='v %.9f %.9f %.9f')
            np.savetxt(f,faces+1,fmt='f %d %d %d')
        reloaded, topology = load_obj(obj)
        assert np.array_equal(topology,faces) and np.max(np.abs(reloaded-vertices)) < 1e-8
        objects.append(obj)
        oblique = mat([0.,np.pi/2,0.])
        whole = render_pair(reloaded,topology,(root,root@oblique),(key+' Front',key+' Side'))
        assets[key+'_obj'] = save_image(key+'_obj',whole)
        overview.append(cv2.resize(whole,None,fx=.68,fy=.68,interpolation=cv2.INTER_AREA))
        closeups = []
        for i,side in enumerate(SIDES):
            hand_labels = [20+i] + list(range(25+15*i,40+15*i))
            hand_faces = topology[np.isin(labels,hand_labels)[topology].sum(1)>=2]
            indices, inverse = np.unique(hand_faces,return_inverse=True)
            basis = palm_basis(joints[HAND_JOINTS[i]])
            closeups.append(render_pair(reloaded[indices],inverse.reshape(hand_faces.shape),
                (basis,basis@oblique),(key+' '+side+' '+hands[side]['source'],side+' profile')))
        assets[key+'_hands'] = save_image(key+'_hands',np.vstack(closeups))
        views = score(row,joints,baseline_joints,camera_models,transforms)
        count = sum(v['count'] for v in views.values())
        squared = sum(v['sum_squared_px'] for v in views.values())
        cases[key] = dict(views=views, count=count, sum_squared_px=squared,
            rmse_px=float(np.sqrt(squared/count)), chosen_body=selected['selected'][-1],
            optimizer_checkpoint=diagnostic['selected_step'][n],
            converged=diagnostic['convergence_pass'][n], hands=hands, joint_drift_mm=float(drift.max()),
            wrist_drift_mm=float(drift[[20,21]].max()),
            head_residual_mm=float(1000*np.linalg.norm(joints[15]-row['head_position'])),
            obj=dict(name=obj.name, sha256=sha(obj), vertices=len(vertices), faces=len(faces)))
        print(key, cases[key]['rmse_px'], {k:v['source'] for k,v in hands.items()}, flush=True)
    assets['overview'] = save_image('overview',np.vstack([
        np.hstack(overview[i:i+2]) for i in range(0,len(overview),2)]))
    archive = OUT/'video003_midshoulder_dv3_wilor_OBJ.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in objects:
            z.write(p,p.name)
    with zipfile.ZipFile(archive) as z:
        from hashlib import sha256
        assert z.testzip() is None and len(z.namelist()) == len(objects)
        assert all(sha256(z.read(p.name)).hexdigest() == sha(p) for p in objects)
    total = sum(c['count'] for c in cases.values())
    rmse = float(np.sqrt(sum(c['sum_squared_px'] for c in cases.values())/total))
    write(RUN/'evidence/results.json',dict(cases=cases,assets=assets, steps=fit['steps'],
        aggregate=dict(count=total, rmse_px=rmse), selected_sha256=sha(folder/'selected.npz'),
        archive=dict(name=archive.name, sha256=sha(archive), count=len(objects)),exit_status=0))


if __name__ == '__main__':
    main()
