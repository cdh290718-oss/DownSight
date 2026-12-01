"""Prepare contact sheets for visual review of both camera frames."""
from pathlib import Path
import cv2
import numpy as np
from egosmplx_pipeline.io import read,sha,write

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[1]
SOURCE=ROOT/'outputs/video34_dv3_wrist_gated_20261129'
RECEIPT=RUN.parent/'2026-11-29_video34_dv3_wrist_gated/evidence/inputs.json'

def main():
    receipt=read(RECEIPT)
    evidence={}
    for clip in ('003','004'):
        for start in (1,6):
            rows=[]
            for n in range(start,start+5):
                key=f'v{clip}_{n:02d}'
                images=[]
                for view,digest in zip(('left','right'),receipt['cases'][key]['images']):
                    path=SOURCE/'images'/f'{key}_{view}.png'
                    assert sha(path)==digest
                    original=cv2.imread(str(path))
                    # Hands are near the top of these images. Include the upper 360 pixels.
                    frame=cv2.resize(original[:360],(800,225),interpolation=cv2.INTER_AREA)
                    frame=cv2.copyMakeBorder(frame,30,0,0,0,cv2.BORDER_CONSTANT,value=(30,30,30))
                    cv2.putText(frame,f'{key} cam{3 if view=="left" else 4}',(12,21),
                                cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA)
                    images.append(frame)
                rows.append(np.hstack(images))
            target=RUN/'assets'/f'video{clip}_{start:02d}_{start+4:02d}.jpg'
            assert cv2.imwrite(str(target),np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,94])
            evidence[target.name]=sha(target)
    write(RUN/'evidence/contact.json',dict(images=evidence,exit_status=0))

if __name__=='__main__':
    main()
