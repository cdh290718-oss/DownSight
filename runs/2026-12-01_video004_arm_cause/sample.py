"""Replay camera clocks and extract a short window around the exact archived pair."""
import os
from pathlib import Path
import sys

import cv2
import numpy as np

from egosmplx_pipeline.io import read, sha, write

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = Path(os.environ['DOWNSIGHT_ARM_AUDIT_OUT'])
RESULTS = OUT/'results'
ARCHIVE = ROOT/'outputs/video34_uniform_v5_20261127'
EARLIER = RUN.parent/'2026-11-27_video34_uniform_v5'
KEY = 'v004_09'
OFFSETS = (-110,-80,-55,-35,-20,-10,0,10,20,35,55,80)
SIDES = ('left','right')


def main():
    sys.path.insert(0,str(RUN.parent/'2026-11-25_realvideo4_dv3'))
    from fileset import SESSION
    from frames import timestamps

    cv2.setNumThreads(1)
    archive = next(r for r in read(EARLIER/'evidence/frames.json') if r['pair']==KEY)
    paths = [next((SESSION/'videos'/f'{s}_lower').glob('*_004.mp4')) for s in SIDES]
    csv = [p.with_name(p.stem+'_时间戳.csv') for p in paths]
    clocks = [timestamps(p) for p in csv]
    videos = [cv2.VideoCapture(str(p)) for p in paths]
    center = archive['views']['left']['index_zero_based']
    start_time = max(c[0] for c in clocks)
    rows = []
    try:
        for n,offset in enumerate(OFFSETS):
            pair = f'near_{n:02d}'
            left = center+offset
            assert 0<=left<len(clocks[0])
            right = int(np.argmin(abs(clocks[1]-clocks[0][left])))
            row = dict(pair=pair,left_offset=offset,relative_s=float((clocks[0][left]-start_time)/1e7),
                       sync_ms=float(abs(clocks[1][right]-clocks[0][left])/1e4),views={})
            for side,cap,i in zip(SIDES,videos,(left,right)):
                cap.set(cv2.CAP_PROP_POS_FRAMES,i)
                ok,frame = cap.read()
                assert ok and frame.shape==(720,1280,3) and cap.get(cv2.CAP_PROP_POS_FRAMES)==i+1
                dst = OUT/'images'/f'{pair}_{side}.png'
                assert not dst.exists() and cv2.imwrite(str(dst),frame)
                if offset==0:
                    old = ARCHIVE/'images'/f'{KEY}_{side}.png'
                    assert sha(old)==archive['views'][side]['frame'] and i==archive['views'][side]['index_zero_based']
                    assert np.array_equal(frame,cv2.imread(str(old)))
                row['views'][side] = dict(index=i,image_sha256=sha(dst))
            rows.append(row)
    finally:
        for cap in videos:
            cap.release()
    write(OUT/'frames.json',rows)  # Same frame list consumed by the original detector entry.
    write(RESULTS/'evidence/frames.json',dict(target=KEY,zero_offset=int(OFFSETS.index(0)),frames=rows,
          source_video_sha256=[sha(p) for p in paths],clock_sha256=[sha(p) for p in csv],
          same_target_pixels=True,exit_status=0))
    print('Extracted',len(rows),'synchronized neighbouring pairs',flush=True)


if __name__=='__main__':
    main()
