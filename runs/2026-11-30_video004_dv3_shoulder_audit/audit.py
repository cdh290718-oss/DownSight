"""Locate the shoulder surface fold before applying the WiLoR hand pose."""
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
P = RUN.parent / '2026-11-30_video34_wrist_angle_projection'
spec = spec_from_file_location('before_after_projection', P / 'project.py')
proj = module_from_spec(spec)
spec.loader.exec_module(proj)
gate, src, read, sha, write = proj.gate, proj.src, proj.read, proj.sha, proj.write
from inspect_obj import self_intersections

KEY = 'v004_09'
# Crops enclose the user's marked regions in native 1280x720 pixels.
ROIS = ((374, 415, 574, 615), (680, 370, 920, 570))
SHOULDER_RADIUS_M = .17


def camera_surface(vertices, faces, labels, photo, ray):
    scene = proj.make_scene(vertices, faces)
    overlay, _ = proj.mesh_overlay(scene, len(faces), labels, photo, ray)
    hits = scene.cast_rays(o3d.core.Tensor(ray), nthreads=1)
    ids = hits['primitive_ids'].numpy()
    hit = ids < len(faces)
    normal = hits['primitive_normals'].numpy()[hit]
    # Isolate the mesh from shirt texture and show its own surface normals.
    light = (.25 + .75*np.abs(np.sum(normal*ray[hit,3:],axis=1)).clip(0.,1.))
    mesh = np.full_like(photo, 28)
    mesh.reshape(-1,3)[hit] = np.rint(light[:,None]*np.array([236,223,203])).astype(np.uint8)
    return overlay, mesh, ids.reshape(photo.shape[:2])


def cropsheet(images, titles, crop):
    x0,y0,x1,y1 = crop
    panels = []
    for label,image in zip(titles,images):
        tile = cv2.resize(image[y0:y1,x0:x1],None,fx=2.,fy=2.,interpolation=cv2.INTER_LINEAR)
        left = (480-tile.shape[1])//2
        tile = cv2.copyMakeBorder(tile,0,0,left,480-tile.shape[1]-left,cv2.BORDER_CONSTANT,value=proj.DARK)
        tile = cv2.copyMakeBorder(tile,36,0,0,0,cv2.BORDER_CONSTANT,value=proj.DARK)
        proj.label(tile,label,(10,23),.62)
        panels.append(tile)
    return np.vstack(panels)


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cases, fits = gate.inputs()
    row = cases[KEY]
    body, pack, transforms = row['body'], row['pack'], row['views']
    inputs = read(proj.GATED / 'evidence/inputs.json')
    angle_data = read(proj.ANGLE / 'evidence/results.json')
    assert angle_data['body_fits'] == fits
    record = angle_data['cases'][KEY]
    model, Camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    proj.RUN = RUN
    verts, joints = src.mesh(layer,body,pack)
    faces = np.asarray(model.face,np.int32)
    obj_path = proj.MESHES / record['obj']['name']
    assert sha(obj_path) == record['obj']['sha256']
    other, other_faces = src.load_obj(obj_path)
    assert np.array_equal(faces,other_faces)
    parts = proj.groups(layer,faces)
    labels = np.zeros(len(faces),np.uint8)
    for i,key in enumerate(('head','L_hand','R_hand'),1):
        labels[parts==key]=i
    camera_paths = gate.cameras()
    assert [sha(p) for p in camera_paths]==inputs['cameras']
    stereo_scores = src.score(row['row'],joints,joints,[Camera(p) for p in camera_paths],transforms)
    assert max(abs(stereo_scores[e]['rmse_px'] - record['views'][e]['rmse_px']) for e in stereo_scores)<1e-5
    candidate_meshes = {'dv3':verts,'gated':other}
    ext = []
    crop_data = {}
    used_faces = []
    for i,(eye,transform,camera,roi) in enumerate(zip(src.SIDES,transforms,camera_paths,ROIS)):
        name = f'cam{i+3}'
        image = gate.OUT/'images'/f'{KEY}_{eye}.png'
        assert sha(image)==inputs['cases'][KEY]['images'][i]
        photo = cv2.imread(str(image))
        assert photo.shape==(720,1280,3)
        ray = proj.units_by_eye(transform,read(camera),photo.shape[1::-1])
        renderings = {n:camera_surface(v,faces,labels,photo,ray) for n,v in candidate_meshes.items()}
        panels = [renderings['dv3'][0],renderings['dv3'][1],renderings['gated'][1]]
        captions = [f'{name} Dv3 overlay',f'{name} Dv3 mesh only',f'{name} wrist-gated mesh only']
        ext.append(cropsheet(panels,captions,roi))
        x0,y0,x1,y1 = roi
        result = {}
        for stage, (_,_,ids) in renderings.items():
            inside=ids[y0:y1,x0:x1]
            visible=inside[inside<len(faces)]
            result[stage] = {'pixels_by_surface':dict(Counter(parts[visible])),
                             'visible_face_count':len(np.unique(visible))}
            used_faces.extend(np.unique(visible))
        before = renderings['dv3'][2][y0:y1,x0:x1]
        after = renderings['gated'][2][y0:y1,x0:x1]
        result['ray_face_agreement_pct'] = float(100*np.mean(before==after))
        crop_data[name] = dict(roi_native_px=roi,sha256=sha(image),**result)
    roi_vertices = np.unique(faces[np.unique(used_faces)])
    drift = 1000*np.linalg.norm(verts-other,axis=1)
    template = layer.v_template.numpy()
    ref_joints = (layer.J_regressor@layer.v_template).numpy()
    weighted_region = np.zeros(len(template),bool)
    for joint in (16,17):
        weighted_region |= np.linalg.norm(template-ref_joints[joint],axis=1)<SHOULDER_RADIUS_M
    region = weighted_region[faces].all(1) & np.isin(parts,['trunk','L_upperarm','R_upperarm'])
    subset = faces[region]
    joint_labels = parts[region]
    intersections = {}
    for name, mesh in candidate_meshes.items():
        pairs = self_intersections(mesh,subset)
        intersections[name] = dict(total=len(pairs),
                                    pairs=dict(Counter(' / '.join(sorted((joint_labels[i],joint_labels[j])))
                                                       for i,j in pairs)))
    report = dict(shoulder_region_radius_m=SHOULDER_RADIUS_M,
                  region_face_count=len(subset), shoulder_intersections=intersections,
                  shoulder_vertex_max_delta_mm=float(drift[np.unique(subset)].max()),
                  crop_visible_vertex_max_delta_mm=float(drift[roi_vertices].max()),
                  crops=crop_data, body_fits=fits,
                  shoulder_elbow_points={eye:[p for p in values['points'] if p['joint'].endswith(('Shoulder','Elbow'))]
                                         for eye,values in stereo_scores.items()},
                  gated_obj_sha256=sha(obj_path),
                  gallery=proj.save(KEY+'_shoulder_crops',np.hstack(ext)),exit_status=0)
    write(RUN/'evidence/results.json',report)
    print(report['shoulder_intersections'],report['shoulder_vertex_max_delta_mm'])
    for eye,data in crop_data.items():
        print(eye,data['ray_face_agreement_pct'],data['dv3']['pixels_by_surface'])


if __name__ == '__main__':
    main()
