"""Measure the image-coordinate shift of the RoboMoCap forefoot labels."""
import argparse
import importlib.util
from pathlib import Path
import subprocess

import cv2
import numpy as np
import smplx
import torch

from egosmplx_pipeline.io import read, sha, write

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUTS = ROOT / 'outputs'
FLOW = OUTS / 'robomocap_foot_flow_20261211'
MAPPING = OUTS / 'robomocap_sapiens2_22_preflight_20261210/joint_mapping.json'
SOURCE = RUN.parent / '2026-12-11_robomocap_foot_alignment/check.py'
spec = importlib.util.spec_from_file_location('robo_foot_labels_geometry', SOURCE)
source = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
IDS = (7, 8, 10, 11)
SIDES = ('left', 'right')


def reconstruct(layer, params, shape):
    n = len(params['body_pose'])
    values = dict(params, betas=np.broadcast_to(shape, (n, len(shape))).copy())
    for k, d in (('jaw_pose', 3), ('leye_pose', 3), ('reye_pose', 3), ('expression', 10)):
        values[k] = np.zeros((n, d), np.float32)
    with torch.no_grad():
        joints = layer(**{k: torch.as_tensor(v, dtype=torch.float32) for k, v in values.items()},
                       return_verts=False).joints.numpy()
    return joints[:, :22]


def compare(index, tag, archive, names):
    clip = archive['candidates'][index]
    base, short, action = source.preview.CANDIDATES[index]
    checked, paths = source.preview.choose_window(OUTS/base/'data/actions'/short, action)
    assert checked == clip
    old, pelvis, betas, gender, motion_clock = source.load_motion(paths['motion'], clip)
    fixed = FLOW/tag/'regenerated.npz'
    with np.load(fixed, allow_pickle=False) as data:
        assert data['frames'].tolist() == clip['left_frames']
        np.testing.assert_array_equal(data['betas'], betas)
        for k in old.keys()-{'body_pose'}:
            np.testing.assert_array_equal(old[k], data[k])
        repaired = dict(old, body_pose=data['body_pose'])
    weights = source.WEIGHTS/f'SMPLX_{gender.upper()}.npz'
    layer = smplx.SMPLX(str(weights), gender=gender, num_betas=len(betas),
                        flat_hand_mean=True, use_pca=False).eval()
    initial = reconstruct(layer, old, betas)
    final = reconstruct(layer, repaired, betas)
    np.testing.assert_allclose(initial[:,0], pelvis, rtol=0, atol=2e-6)
    fixed_ids = [j for j in range(22) if j not in IDS[2:]]
    np.testing.assert_array_equal(initial[:,fixed_ids], final[:,fixed_ids])
    extent = 1000*np.linalg.norm(final[:,IDS]-initial[:,IDS],axis=-1)
    cams=read(paths['calibration'])['cameras']
    pixel_distances, evidence = [], []
    with np.load(paths['cameras'], allow_pickle=False) as poses, np.load(paths['times'], allow_pickle=False) as times, \
         np.load(paths['motion'], allow_pickle=False) as motion:
        for e in SIDES:
            frame_ids = clip[f'{e}_frames']
            eye_time = times[f'head_{e}_eye_t'][frame_ids]
            selected = source.preview.nearest_indices(motion['t'],eye_time)
            np.testing.assert_array_equal(motion['t'][selected],motion_clock)
            camera = transform = None
            pred, truth, dims = [], [], []
            for i,f in enumerate(frame_ids):
                camera, transform = source.camera_files(cams,poses,e,f)
                pred.append(source.project(initial[i,list(IDS)],transform,camera))
                truth.append(source.project(final[i,list(IDS)],transform,camera))
                dims.append([camera['width'],camera['height']])
            pred, truth, dims = np.asarray(pred), np.asarray(truth), np.asarray(dims)[:,None,:]
            before = np.isfinite(pred).all(axis=-1) & ((pred>=0)&(pred<dims)).all(axis=-1)
            after = np.isfinite(truth).all(axis=-1) & ((truth>=0)&(truth<dims)).all(axis=-1)
            valid=before&after
            pixels=np.linalg.norm(truth-pred,axis=-1)
            for i,f in enumerate(frame_ids):
                evidence.append(dict(eye=e, frame=f, valid_original=before[i].tolist(), valid_repaired=after[i].tolist(),
                                     pixel_shift=[float(v) if keep else None for v,keep in zip(pixels[i],valid[i])]))
            pixel_distances.append(np.where(valid,pixels,np.nan))
    pixel_distances=np.concatenate(pixel_distances,axis=0)
    summary={}
    for j,name in enumerate(names):
        data=pixel_distances[:,j]
        kept=data[np.isfinite(data)]
        assert len(kept)
        summary[name]=dict(common_views=len(kept),median_px=float(np.median(kept)),
                           p95_px=float(np.percentile(kept,95)),max_px=float(kept.max()),
                           median_3d_mm=float(np.median(extent[:,j])),max_3d_mm=float(extent[:,j].max()))
    return dict(session=clip['session'], frames=clip['frames'], summary=summary, rows=evidence,
                motion_sha256=sha(paths['motion']), regenerated_sha256=sha(fixed),
                camera_poses_sha256=sha(paths['cameras']), calibration_sha256=sha(paths['calibration']))


def main(out):
    archive=read(OUTS/'robomocap_alternate_clip_20261211/verification.json')
    mapping={row['smplx_id']:row for row in read(MAPPING)['mapping']}
    names=[mapping[i]['name'] for i in IDS]
    opening=[mapping[i] for i in IDS]
    assert [row['channel'] for row in opening]==[13,14,312,313]
    sessions=[compare(i,tag,archive,names) for i,tag in enumerate(('DR03_session003','D03_session013'))]
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    write(out/'verification.json',dict(mapping=opening,mapping_sha256=sha(MAPPING),sessions=sessions,
                                      execution_head=head,worktree_dirty=True,exit_status=0))
    for row in sessions:
        print(row['session'],row['summary'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    main(args.out.resolve())
