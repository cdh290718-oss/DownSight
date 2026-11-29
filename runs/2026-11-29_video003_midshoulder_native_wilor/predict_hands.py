"""Retain MANO's native wrist rotation from rectified single-view WiLoR."""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from egosmplx_pipeline import wilor_predict as wilor

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
REFERENCE = RUN.parent / '2026-11-25_realvideo4_dv3'
sys.path.insert(0, str(REFERENCE))
from fileset import SIDES, cameras, read, sha, write
from calibrate import projection

OUT = ROOT / 'outputs/video003_midshoulder_native_wilor_20261129'
ARCHIVE = ROOT/'outputs/video34_uniform_v5_20261127'
FRAME_SOURCE = RUN.parent/'2026-11-27_video003_strict_v5/evidence/frames.json'


def main():
    cv2.setNumThreads(1)
    cfg = read(ROOT/'configs/pipeline.head01.developer.json')
    paths = cfg['paths']
    weights = {key:sha(Path(paths[field])) for key,field in
               (('wilor','wilor_checkpoint'), ('detector','wilor_detector'))}
    assert all(cfg['checkpoint_sha256'][key] == val for key,val in weights.items())
    model, settings = wilor.load_wilor(paths['wilor_checkpoint'], paths['wilor_config'])
    model = model.cuda().eval()
    detector = wilor.load_yolo_detector(paths['wilor_detector']).to('cuda')
    cameras_paths = cameras()
    assert [sha(p) for p in cameras_paths] == read(REFERENCE/'evidence/calibration.json')['converted']
    rectification = read(RUN.parent/'2026-11-27_vidihand2_wrist/evidence/video.json')
    frames = read(FRAME_SOURCE)
    records = {}
    for eye, path in zip(SIDES, cameras_paths):
        cam = read(path)
        width, height = rectification['clip003_'+eye]['size']
        K = np.array(rectification['clip003_'+eye]['K'])
        y, x = np.indices((height, width))
        rays = np.stack([x,y,np.ones_like(x)], axis=-1).reshape(-1,3) @ np.linalg.inv(K).T
        remap = projection(rays, cam).reshape(height,width,2).astype('f')
        for row in frames:
            pair = row['pair']
            key = f'{pair}_{eye}'
            image_file = ARCHIVE/'images'/f'{key}.png'
            digest = sha(image_file)
            assert digest == row['views'][eye]['frame']
            frame = cv2.remap(cv2.imread(str(image_file)), remap, None, cv2.INTER_LINEAR)
            detections = detector(frame, conf=.20, verbose=False)[0].boxes
            classes = detections.cls.cpu().numpy().astype(int)
            scores = detections.conf.cpu().numpy()
            boxes = detections.xyxy.cpu().numpy()
            keep = []
            for cls in (0,1):
                idx = np.flatnonzero(classes == cls)
                if len(idx):
                    keep.append(idx[scores[idx].argmax()])
            record = dict(image_sha256=digest, hands={})
            records[key] = record
            if not keep:
                print(key, 'no hands', flush=True)
                continue
            source = wilor.ViTDetDataset(settings, frame, boxes[keep], classes[keep].astype(float),
                                         rescale_factor=2.)
            loader = torch.utils.data.DataLoader(source, batch_size=len(keep))
            batch = wilor.recursive_to(next(iter(loader)), 'cuda')
            with torch.no_grad():
                params = model(batch)['pred_mano_params']
                eye_matrix = torch.eye(3, device='cuda').reshape(1,1,3,3)
                rest = model.mano(global_orient=eye_matrix.expand(len(keep),1,3,3),
                    hand_pose=eye_matrix.expand(len(keep),15,3,3), betas=params['betas'],
                    pose2rot=False).joints[:,:21].cpu().numpy()
            for n, idx in enumerate(keep):
                side = SIDES[classes[idx]]
                mirror_x = 1 if side == 'right' else -1
                location = OUT/'hands'/f'{key}_{side}.npz'
                with location.open('xb') as stream:
                    np.savez_compressed(stream, rest=rest[n]*[mirror_x,1,1],
                        global_orient=params['global_orient'][n].cpu().numpy(),
                        hand_pose=params['hand_pose'][n].cpu().numpy())
                record['hands'][side] = dict(confidence=float(scores[idx]), sha256=sha(location))
            print(key, record['hands'], flush=True)
    write(RUN/'evidence/hands.json', dict(views=records, weights=weights, detector_threshold=.20,
                                         perspective_size=[width,height], exit_status=0))


if __name__ == '__main__':
    main()
