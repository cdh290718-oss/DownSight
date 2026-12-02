"""Independently decode the delivered clips and check their frames against source images."""
from pathlib import Path
import json

import cv2
import numpy as np

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[1]
OUT=ROOT/'outputs/video003_standing_projection'
FRAMES=ROOT/'outputs/video003_v8h_5s/all'


def main():
    rows=json.loads((FRAMES/'evidence/frames.json').read_text())
    videos=json.loads((RUN/'evidence/video.json').read_text())
    samples=[0,len(rows)//2,len(rows)-1]
    checks={}
    for name,video in videos.items():
        expected={}
        for i in samples:
            row=rows[i]
            if name in ('left','right'):
                n=row['views'][name]['index_zero_based']
                expected[n]=FRAMES/'images'/(row['pair']+'_'+name+'.png')
            else:
                folder='raw' if name=='original_stereo' else 'mesh'
                expected[i]=OUT/folder/(row['pair']+'.png')
        cap=cv2.VideoCapture(str(ROOT/video['path']))
        errors={}
        count=0
        while True:
            ok,im=cap.read()
            if not ok:
                break
            if count in expected:
                ref=cv2.imread(str(expected[count]))
                assert im.shape==ref.shape
                errors[count]=float(np.mean(cv2.absdiff(im,ref)))
            count+=1
        cap.release()
        assert count==video['frames'] and set(errors)==set(expected) and max(errors.values())<8
        checks[name]=dict(decoded=count,sampled_frame_mean_abs_error_bgr=errors)
    (RUN/'evidence/decodes.json').write_text(json.dumps(checks,indent=2)+'\n')


if __name__=='__main__':
    main()
