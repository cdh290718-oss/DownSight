"""Compare archived custom forearm skinning with a standard SMPL-X forward pass."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT / 'outputs/video004_standard_skinning_20261130'
POSITION = RUN.parent / '2026-11-30_video004_arm_position_sensitivity'
spec = spec_from_file_location('position_sensitivity', POSITION / 'position.py')
position = module_from_spec(spec)
spec.loader.exec_module(position)
staged, balance, prior = position.staged, position.balance, position.prior
proj, gate, src = position.proj, position.gate, position.src
read, write, sha, mat = position.read, position.write, position.sha, position.mat
audit = balance.audit


def render(key, meshes, faces, root, labels, poses, photos, cameras, grids, *, full_view=None):
    if full_view is None:
        bases = (root, root @ mat([0., np.pi/2, 0.]))
        coords = [np.vstack(list(meshes.values())) @ basis for basis in bases]
        centers = [(v.min(0) + v.max(0))*.5 for v in coords]
        zoom = min(min(315/np.ptp(v[:, 0]), 440/np.ptp(v[:, 1])) for v in coords)
    side_panels, stereo_panels, pixels = [], [], {}
    for name, vertices in meshes.items():
        scene = proj.make_scene(vertices, faces)
        eyes = []
        pixels[name] = []
        for i, (transform, photo, camera) in enumerate(zip(poses, photos, cameras)):
            cache = (i, transform.tobytes())
            if cache not in grids:
                grids[cache] = proj.units_by_eye(transform, camera, photo.shape[1::-1])
            overlay, count = proj.mesh_overlay(scene, len(faces), labels, photo, grids[cache])
            eyes.append(proj.header(overlay, f'{key} cam{i+3}  {name}', zip(proj.CATEGORIES, proj.COLORS)))
            pixels[name].append(count)
        stereo_panels.append(np.hstack(eyes))
        if full_view is not None:
            continue
        panels = []
        for label, basis, center in zip(('front', 'side'), bases, centers):
            image = src.free_render(vertices, faces, basis, center, zoom)
            image = cv2.copyMakeBorder(image, 36, 0, 0, 0, cv2.BORDER_CONSTANT, value=src.DARK)
            proj.label(image, f'{name} | {label}', (14, 25))
            panels.append(image)
        side_panels.append(np.hstack(panels))
    presentation = full_view(meshes, faces, root) if full_view is not None else np.vstack(side_panels)
    return dict(mesh_projection=proj.save(key+'_mesh', np.vstack(stereo_panels)),
                full_render=proj.save(key+'_obj', presentation), visible_pixels=pixels)


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cases, fits = gate.inputs()
    sources = read(gate.RUN / 'evidence/inputs.json')
    staged_data = read(Path(staged.__file__).parent / 'evidence/results.json')
    assert staged_data['body_fits'] == fits
    sample_hands = read(gate.RUN / 'evidence/hands.json')['samples']
    angle_gate = read(prior.ANGLE / 'evidence/results.json')['cases']
    fitted09 = read(POSITION / 'evidence/results.json')
    model, Camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    proj.RUN, src.OUT = RUN, gate.OUT
    template = layer.v_template.numpy().astype(float)
    rest = (layer.J_regressor @ layer.v_template).numpy().astype(float)
    weights, parents = layer.lbs_weights.numpy().astype(float), layer.parents.numpy()
    faces = np.asarray(model.face, np.int32)
    labels = np.zeros(len(faces), np.uint8)
    parts = proj.groups(layer, faces)
    for i, name in enumerate(('head','L_hand','R_hand'), 1):
        labels[parts == name] = i
    means = layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral = np.zeros((53,3), np.float32)
    neutral[23:] = -means
    _, rest_hand = src.mesh(layer, neutral, dict(betas=np.zeros(10), global0=np.zeros(3)))
    cam_paths = gate.cameras()
    assert [sha(p) for p in cam_paths] == fitted09['cameras'] == staged_data['cameras'] == sources['cameras']
    camera_data = list(map(read, cam_paths))
    cams = [Camera(p) for p in cam_paths]
    (OUT / 'export').mkdir(exist_ok=True)
    results, grids = {}, {}
    for key, source_dir, old_obj in (
            ('v004_07', staged.OUT, staged_data['cases']['v004_07']['obj']),
            ('v004_09', position.OUT, fitted09['obj'])):
        case = cases[key]
        body, pack, views = case['body'], case['pack'], case['views']
        _, world = prior.fk(body, pack, rest, parents)
        native, receipts = src.attach(body, layer, means, rest_hand, views,
                                      gate.receipts_for_attachment(key, sample_hands[key]), key, world)
        _, native_world = prior.fk(native, pack, rest, parents)
        targets = {i: native_world[20+i] for i, s in enumerate(src.SIDES) if receipts[s]['source'] != 'D v3'}
        fit = balance.Balance(case, rest, parents, cams, native, targets, tuple(targets))
        pose_path = source_dir / (key+'_pose.npz')
        with np.load(pose_path) as archive:
            pose = archive['joint']
            assert all(np.array_equal(archive[name], array) for name, array in pack.items())
        obj_path = source_dir / 'export' / old_obj['name']
        assert sha(obj_path) == old_obj['sha256']
        custom, topology = src.load_obj(obj_path)
        assert np.array_equal(topology, faces)
        rebuilt = staged.skinned(layer, fit, pose, template, weights)
        assert np.max(np.abs(custom - rebuilt)) < 1e-8
        standard, standard_joints = src.mesh(layer, pose, pack)
        fk_joints = prior.fk(pose, pack, rest, parents)[0]
        assert np.max(np.abs(standard_joints[:22] - fk_joints)) < 2e-6
        scores = fit.measure(pose)
        assert max(scores['wrist_target_error_deg'].values()) < .001
        ref = angle_gate[key]['obj']
        ref_path = prior.PREVIOUS / ref['name']
        assert sha(ref_path) == ref['sha256']
        reference, ref_faces = src.load_obj(ref_path)
        assert np.array_equal(ref_faces, faces)
        mesh_path = OUT / 'export' / f'{key}_standard_smplx_cam3_m.obj'
        with mesh_path.open('w') as file:
            file.write(f'# {key} standard SMPL-X skinning in cam3, metres\n')
            np.savetxt(file, standard, fmt='v %.9f %.9f %.9f')
            np.savetxt(file, faces + 1, fmt='f %d %d %d')
        loaded, loaded_faces = src.load_obj(mesh_path)
        assert np.array_equal(faces, loaded_faces) and np.max(np.abs(loaded - standard)) < 1e-8
        standard = loaded
        meshes = {'Custom skinning': custom, 'Standard SMPL-X': standard}
        regions = balance.regions(fit, template, weights, faces)
        metrics = {name: balance.geometry(mesh, reference, regions) for name, mesh in meshes.items()}
        images = []
        for i, eye in enumerate(src.SIDES):
            photo = gate.OUT / 'images' / f'{key}_{eye}.png'
            assert sha(photo) == sources['cases'][key]['images'][i]
            images.append(cv2.imread(str(photo)))
        extra = {}
        for i in targets:
            key_side = src.SIDES[i]
            length = np.linalg.norm(rest[20+i]-rest[18+i]) * 1000
            offsets = [-length, -180., -150., -120., -90., -60., -30., 0.]
            cuts = [audit.section(template, faces, rest[20+i], fit.axes[i], mm) for mm in offsets]
            extra[key_side] = {name: [dict(offset_mm=mm, **audit.metrics(audit.contour(vertices, cut)))
                                       for mm, cut in zip(offsets, cuts)] for name,vertices in meshes.items()}
        results[key] = dict(obj=dict(name=mesh_path.name, sha256=sha(mesh_path)), pose_sha256=sha(pose_path),
                            input_obj_sha256=sha(obj_path), metric_reference_sha256=sha(ref_path), scores=scores,
                            skin_metrics=metrics, section_profiles=extra,
                            **render(key, meshes, faces, world[0], labels, views, images, camera_data, grids))
        print(key, {name: {s: (
            round(arm['sections']['wrist']['equivalent_diameter_mm'],2),
            round(arm['sections']['elbow']['equivalent_diameter_mm'],2),
            round(arm['edges']['twist_ramp']['stretch_p95_pct'],2), arm['local_intersections'])
            for s,arm in m.items()} for name,m in metrics.items()}, flush=True)
    archive = OUT / 'video004_07_09_standard_smplx_OBJ.zip'
    with ZipFile(archive,'x',ZIP_DEFLATED) as z:
        for result in results.values():
            name = result['obj']['name']
            z.write(OUT / 'export' / name, name)
    with ZipFile(archive) as z:
        assert len(z.namelist()) == 2 and z.testzip() is None
        assert all(sha256(z.read(r['obj']['name'])).hexdigest() == r['obj']['sha256'] for r in results.values())
    write(RUN / 'evidence/results.json', dict(cases=results,cameras=sources['cameras'],
          archive=dict(name=archive.name,sha256=sha(archive)),exit_status=0))


if __name__ == '__main__':
    main()
