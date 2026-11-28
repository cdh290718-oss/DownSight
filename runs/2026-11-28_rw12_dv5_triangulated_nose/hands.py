from pathlib import Path
import sys
import cv2
import numpy as np

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT / 'outputs/rw12_dv5_triangulated_nose_20261128'
sys.path.insert(0,str(RUN.parent/'2026-11-27_vidihand2_comparison'))
import predict
sys.path.insert(0,str(RUN.parent/'2026-11-25_realvideo4_dv3'))
from calibrate import projection

def inputs():
    K = np.asarray(predict.videos['clip003_left']['K'])
    y,x = np.indices((480,640))
    rays = np.stack([x,y,np.ones_like(x)],-1).reshape(-1,3) @ np.linalg.inv(K).T
    data = predict.read(RUN.parent/'2026-11-28_rw12_headonly/evidence/inputs.json')['rows']
    for side in ('left','right'):
        camera = predict.read(ROOT/'outputs/rw_frozen200_golden_d_20261118'/f'camera_{side}.json')
        ad = camera['input_adapter']
        coords = ((projection(rays,camera)-ad['offset'])/ad['scale']).reshape(480,640,2).astype('f')
        for pair,row in sorted(data.items()):
            path = ROOT/'outputs/rw12_headonly_20261128/images'/f'{pair}_{side}.png'
            assert predict.digest(path) == row['eyes'][side]['image_sha256']
            img = cv2.remap(cv2.imread(str(path)),coords,None,cv2.INTER_LINEAR)
            yield f'{pair}_{side}',dict(K=K,center_index=0),img[None,:,:,::-1]

predict.inputs = inputs
predict.OUT = OUT
import json
(RUN/'evidence/predictions.json').write_text(json.dumps(predict.wilor(),indent=2)+'\n')
