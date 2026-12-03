"""Reproject the requested 60 ms standing presentation on its full stereo timeline."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import cv2
import numpy as np

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT/'outputs/video003_v9h_smoother_projection'
sys.path.insert(0,str(RUN.parent/'2026-12-03_video003_v9h_standing_rerender'))
import rerender as reference
from rerender import torso, floor, src, read, write, sha, model_rot, rotvec
from paths_local import REAL, SIDES, cameras


def recover(layer, rows, t, patches):
    poses, roots, headings, betas, _ = reference.load_track(rows)
    parents = layer.parents.numpy()
    rest = (layer.J_regressor@layer.v_template).numpy()
    means = layer.pose_mean.numpy().reshape(-1,3)[25:]
    smooth, rootvec, view, *_ = torso.old.smooth_poses(poses,roots,headings,parents,means,torso.old.time_weights(t))
    bases, origins, axes = reference.floor_tracks(layer,smooth,rootvec,view,betas,patches,floor.floor_frame)
    stabilized = reference.stabilize_torso(smooth,model_rot(rootvec),bases,axes,rest,parents)
    body, root, target, _ = reference.standing_track(
        layer,stabilized,rootvec,bases,origins,rest,parents,betas,patches)
    body, root = reference.post_filter(body,root,root,parents,means,t,.060)
    return body, rotvec(root), stabilized, rootvec, bases, origins, target, betas


def verify_sample_decode(videos, keys):
    indices = [0,len(keys)//2,692,len(keys)-1]
    checks = {}
    for kind,key in [('raw','original'),('mesh','projection')]:
        result = videos[key]
        cap = cv2.VideoCapture(str(ROOT/result['path']))
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==len(keys)
        values = {}
        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES,i)
            valid,image = cap.read()
            assert valid and image.shape==(720,2560,3)
            raw = cv2.imread(str(OUT/kind/(keys[i]+'.png')))
            error = float(np.mean(cv2.absdiff(image,raw)))
            assert error<8.
            values[keys[i]] = error
        cap.release()
        checks[key] = values
    return checks


def main():
    torso.old.arm_job.early.torch.set_num_threads(1)
    cv2.setNumThreads(1)
    proj = torso.old.arm_job.proj
    av = torso.module('stereo_video_helpers',ROOT/'runs/2026-12-02_video003_standing_projection/project_clip.py')
    av.OUT = OUT
    bins = Path(read(ROOT/'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    selection = read(reference.RUN/'evidence/video.json')
    movie = ROOT/selection['path']
    assert sha(movie)==selection['sha256']
    info = av.probe(bins,movie)
    ticks = np.asarray([f['pts'] for f in info['frames']],dtype=np.int64)
    assert info['streams'][0]['time_base']=='1/60000'
    av.END = info['streams'][0]['duration_ts']
    manifest = reference.FULL/'all/evidence/frames.json'
    source = read(ROOT/'runs/2026-12-03_video003_v9h_full/evidence/sequence.json')
    assert sha(manifest)==source['sync_manifest_sha256']
    rows = read(manifest)
    t = np.asarray([r['pts_s'] for r in rows])
    assert len(rows)==selection['frames'] and np.array_equal(ticks,np.rint(t*60000))
    keys = [r['pair'] for r in rows]

    calibration = read(REAL/'evidence/calibration.json')
    cam_paths = cameras()
    assert [sha(p) for p in cam_paths]==calibration['converted']
    transforms = [np.eye(4),np.array(calibration['T'])]
    grids = [proj.units_by_eye(m, read(p), (1280,720)) for m,p in zip(transforms,cam_paths)]
    model,_ = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face,np.int32)
    parts = proj.groups(layer,faces)
    classes = np.zeros(len(faces),np.uint8)
    for i,category in enumerate(('head','L_hand','R_hand'),1):
        classes[parts==category] = i
    patches = np.asarray(read(floor.PATCHES)['neutral_sole_vertex_patches'])
    body, root, stabilized, old_root, bases, origins, target, betas = recover(layer,rows,t,patches)
    floor.SCALE = 225
    matched_renders = []
    sample_indices = (0,396,692,len(rows)-1)

    def input_images(row):
        photos = []
        for eye in SIDES:
            p = reference.FULL/'all/images'/f"{row['pair']}_{eye}.png"
            assert sha(p)==row['views'][eye]['frame']
            im = cv2.imread(str(p))
            assert im.shape==(720,1280,3)
            photos.append(im)
        return photos

    def project_frame(item):
        key, photos, vertices = item
        scene = proj.make_scene(vertices,faces)
        overlays, counts = zip(*(proj.mesh_overlay(scene,len(faces),classes,photo,grid)
                                 for photo,grid in zip(photos,grids)))
        for folder, panels in [('raw',photos),('mesh',overlays)]:
            path = OUT/folder/(key+'.png')
            assert cv2.imwrite(str(path),np.hstack(panels),[cv2.IMWRITE_PNG_COMPRESSION,1])
        return [[c[name] for name in proj.CATEGORIES] for c in counts]

    def frame_data(i, row):
        mesh, _ = src.mesh(layer,body[i],dict(global0=root[i],betas=betas))
        offset = np.zeros(3)
        offset[[0,2]] = target-mesh[patches].mean(axis=(0,1,2))[[0,2]]
        offset[1] = -mesh[:,1].min()
        display = mesh+offset
        if i in sample_indices:
            sample=torso.render_panel(display,faces,patches,'Standing gesture')
            ok,jpg=cv2.imencode('.jpg',sample,[cv2.IMWRITE_JPEG_QUALITY,94])
            archived=reference.OUT/'frames'/(row['pair']+'.jpg')
            assert ok and jpg.tobytes()==archived.read_bytes(), row['pair']
            matched_renders.append(row['pair'])
        # Restore the calibrated camera placement before the torso display's ground shift.
        mesh_before,_ = src.mesh(layer,stabilized[i],dict(global0=old_root[i],betas=betas))
        basis, origin = bases[i], origins[i]
        height = np.min((mesh_before-origin)@basis[:,1])
        translation = origin+height*basis[:,1]
        vertices = display@basis.T+translation
        assert np.max(np.abs((vertices-translation)@basis-display))<1e-10
        return row['pair'], input_images(row), vertices

    pixels = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for first in range(0,len(rows),24):
            work = [frame_data(i,rows[i]) for i in range(first,min(len(rows),first+24))]
            pixels.extend(pool.map(project_frame,work))
            print('Projected',len(pixels),'of',len(rows),flush=True)
    results = {}
    for kind,key,stem in [('raw','original','video003_synced_original'),
                          ('mesh','projection','video003_v9h_smoother_mesh_stereo')]:
        results[key] = av.stereo_encode(bins,stem,kind,keys,ticks)
        print('Verified',stem,flush=True)
    write(RUN/'evidence/video.json',results)
    write(RUN/'evidence/verification.json',dict(source_receipt_sha256=sha(reference.RUN/'evidence/video.json'),
          source_render_sha256=selection['sha256'],frame_manifest_sha256=sha(manifest),
          camera_sha256=calibration['converted'],categories=proj.CATEGORIES,
          mean_pixels_per_category_by_eye=np.mean(pixels,axis=0).tolist(),
          matched_source_render_frames=matched_renders,decoded_sample_mean_abs_error_bgr=verify_sample_decode(results,keys),
          frame_count=len(rows),exit_status=0))


if __name__=='__main__':
    main()
