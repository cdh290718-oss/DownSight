"""Triage the two affected RoboMoCap sessions in the current training data."""
import argparse
import importlib.util
from collections import Counter
from pathlib import Path
import subprocess

import cv2
import numpy as np
import torch

from egosmplx_pipeline.io import read, sha, write

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUTS = ROOT / 'outputs'
TRAIN = OUTS / 'robomocap_sapiens2_22_20k_diverse_20261211'
ALIGN = OUTS / 'robomocap_foot_alignment_20261211'
spec = importlib.util.spec_from_file_location(
    'training_foot_comparison', RUN.parent / '2026-12-11_robomocap_foot_alignment/check.py',
)
geometry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(geometry)


def session_audit(samples, clip, i, tag):
    base, part, _ = geometry.preview.CANDIDATES[i]
    dataset = OUTS / base / 'data' / 'actions' / part
    rows = np.flatnonzero(samples['session'] == clip['session'])
    raw_indices = np.asarray([int(Path(str(samples['images'][row])).stem.split('_')[0]) for row in rows])
    eyes = samples['eye'][rows]
    with np.load(dataset/'videos/frame_timestamps.npz', allow_pickle=False) as timing, \
         np.load(dataset/'motions/smplx.npz', allow_pickle=False) as motion:
        sample_times = np.empty(len(rows))
        for eye in ('left','right'):
            mask = eyes == eye
            sample_times[mask] = timing[f'head_{eye}_eye_t'][raw_indices[mask]]
        official = geometry.preview.nearest_indices(motion['t'], sample_times)
        unique, inverse = np.unique(official, return_inverse=True)
        max_sync = float(np.abs(motion['t'][official]-sample_times).max()*1000.)
    keys = dict(official_motion_indices=unique.tolist())
    motion_path = dataset/'motions/smplx.npz'
    params,pelvis,beta,gender,times = geometry.load_motion(motion_path,keys)
    model = geometry.mesh(params,pelvis,beta,gender,True)
    markers_path = ALIGN/f'{tag}_markers.npz'
    markers, _, valid_markers = geometry.marker_motion(markers_path,times)
    _, fitted_direction = geometry.direction(model[1])
    _, marker_direction = geometry.direction(markers)
    fit = geometry.inclination(fitted_direction)[inverse]
    marker = geometry.inclination(marker_direction)[inverse]
    valid = valid_markers[inverse] & samples['valid'][rows][:,[10,11]]
    error = np.abs(fit-marker)
    window = {e:set(clip[f'{e}_frames']) for e in ('left','right')}
    in_window = np.asarray([frame in window[e] for e,frame in zip(eyes,raw_indices)])
    counts = {}
    for name,select in [('all',np.ones(len(rows),bool)),('previously_verified_window',in_window),('outside_window',~in_window)]:
        eligible=valid & select[:,None]
        counts[name]=dict(
            images=int(select.sum()), valid_label_counts=eligible.sum(axis=0).tolist(),
            over_deg={str(k):dict(joint_labels=int((eligible & (error>k)).sum()),
                                images=int((eligible & (error>k)).any(axis=1).sum()))
                      for k in (10,20,30,45)},
        )
    records = []
    for k,sample in enumerate(rows):
        records.append(dict(row=int(sample), eye=str(eyes[k]), frame=int(raw_indices[k]),
                            verified_window=bool(in_window[k]), valid=valid[k].tolist(),
                            forefoot_roll_difference_deg=[float(a) if keep else None for a,keep in zip(error[k],valid[k])]))
    return dict(session=clip['session'], split=dict(Counter(samples['split'][rows].tolist())),
                counts=counts, rows=records, maximum_body_sync_ms=max_sync, markers_sha256=sha(markers_path),
                motion_sha256=sha(motion_path), model_sha256=model[3])


def main(out):
    status_before=read(TRAIN/'status.json')
    data=TRAIN/'samples.npz'
    with np.load(data,allow_pickle=False) as packed:
        samples={k:packed[k] for k in ('session','split','images','eye','valid')}
    prep=read(TRAIN/'preparation.json')
    assert sha(data)==prep['dataset_sha256']
    archive=read(OUTS/'robomocap_alternate_clip_20261211/verification.json')
    results=[session_audit(samples,archive['candidates'][i],i,tag)
             for i,tag in enumerate(('DR03_session003','D03_session013'))]
    train_counts=dict(Counter(samples['split'].tolist()))
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    report=dict(training_data_sha256=prep['dataset_sha256'],split_counts=train_counts,
                existing_training_status_during_check=status_before, execution_head=head, exit_status=0,
                scope='fit versus shoe-marker forefoot roll screening in two sessions', sessions=results)
    write(out/'verification.json',report)
    for row in results:
        print(row['session'],row['split'],row['counts'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    main(args.out.resolve())
