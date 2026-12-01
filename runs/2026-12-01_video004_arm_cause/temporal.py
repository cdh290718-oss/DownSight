"""Read the same detector around frame 09 and visualize nearby arm trajectories."""
import cv2
import numpy as np

from audit_helpers import Context,ARM_IDS,CHAINS,CHANNELS,project,triangulate,unit
from diagnose import save
from egosmplx_pipeline.io import read,sha,write
from sample import OUT,RESULTS,EARLIER,SIDES

COLORS = ((242,168,40),(25,114,245))


def annotated(image,points,model=None):
    for side,(chain,color) in enumerate(zip(((0,1,2),(3,4,5)),COLORS)):
        if model is not None:
            line = np.rint(model[list(chain)]).astype('i')
            cv2.polylines(image,[line],False,(25,25,25),7,cv2.LINE_AA)
            cv2.polylines(image,[line],False,color,4,cv2.LINE_AA)
            for p in line:
                cv2.circle(image,tuple(p),7,color,2,cv2.LINE_AA)
        for name,index in zip(('S','E','W'),chain):
            xy = tuple(np.rint(points[index]).astype('i'))
            color_marker = (245,226,45) if model is not None else color
            cv2.drawMarker(image,xy,(25,25,25),cv2.MARKER_TILTED_CROSS,18,4,cv2.LINE_AA)
            cv2.drawMarker(image,xy,color_marker,cv2.MARKER_TILTED_CROSS,18,2,cv2.LINE_AA)
            label = ('L' if side==0 else 'R')+name
            cv2.putText(image,label,(xy[0]+9,xy[1]-7),cv2.FONT_HERSHEY_SIMPLEX,.52,(27,27,27),3,cv2.LINE_AA)
            cv2.putText(image,label,(xy[0]+9,xy[1]-7),cv2.FONT_HERSHEY_SIMPLEX,.52,(247,247,247),1,cv2.LINE_AA)
    return image


def header(image,text):
    image = cv2.copyMakeBorder(image,28,0,0,0,cv2.BORDER_CONSTANT,value=(36,34,32))
    cv2.putText(image,text,(10,19),cv2.FONT_HERSHEY_SIMPLEX,.56,(245,245,245),1,cv2.LINE_AA)
    return image


def report_motion(points,geometry):
    if not all(k in points for k in (*ARM_IDS,1,2)):
        return {}
    shoulder = (points[16]+points[17])/2
    pelvis = (points[1]+points[2])/2
    up = unit(shoulder-pelvis)
    side = points[16]-points[17]
    side = unit(side-up*(up@side))
    forward = np.cross(side,up)
    data = {}
    for name,(s,e,w) in CHAINS.items():
        upper = unit(points[e]-points[s])
        forearm = unit(points[w]-points[e])
        cross = np.cross(upper,forearm)
        sine = np.linalg.norm(cross)
        point = points[w]-points[s]
        data[name] = dict(wrist_forward_relative_to_shoulder_mm=float(1000*point@forward),
                 elbow_forward_relative_to_shoulder_mm=float(1000*(points[e]-points[s])@forward),
                 bend_deg=float(np.rad2deg(np.arctan2(sine,upper@forearm))),
                 triangulated_segment_lengths_mm=[float(1000*np.linalg.norm(points[b]-points[a]))
                                                   for a,b in ((s,e),(e,w))],
                 plane_normal_in_body_frame=(unit(cross)@np.column_stack((side,up,forward))).tolist() if sine>.17 else None,
                 ray_gap_max_mm=max(geometry[k]['ray_gap_mm'] for k in (s,e,w)))
    return data


def main():
    ctx = Context()
    cv2.setNumThreads(1)
    frame_info = read(RESULTS/'evidence/frames.json')
    old = read(EARLIER/'evidence/detection.json')
    source = OUT/'predictions.json'
    detector = read(OUT/'evidence/detection.json')
    assert detector['predictions_sha256']==sha(source) and detector['weights_sha256']==old['weights_sha256']
    assert detector['base_weights_sha256']==old['base_weights_sha256'] and detector['flip']==old['flip']
    pred = read(source)
    details, saved, original, visual = [],{},[],{}
    view_ids = dict(zip((*ARM_IDS,1,2),(*CHANNELS,9,10)))
    for row in frame_info['frames']:
        points, geometry = {},{}
        fetched = []
        for side in SIDES:
            name = f'{row["pair"]}_{side}.png'
            path = OUT/'images'/name
            assert sha(path)==pred[name]['image_sha256']==row['views'][side]['image_sha256']
            fetched.append(np.asarray(pred[name]['xy']))
        xy = np.stack(fetched)
        for k,channel in view_ids.items():
            if ((xy[:,channel]>=0)&(xy[:,channel]<[1280,720])).all():
                result = triangulate(xy[:,channel],ctx.cameras,ctx.transforms)
                if result is not None:
                    points[k],geometry[k] = result
        offsets = row['left_offset']
        details.append(dict(pair=row['pair'],relative_s=row['relative_s'],left_offset=offsets,sync_ms=row['sync_ms'],
                            observations={str(k):v for k,v in geometry.items()},motion=report_motion(points,geometry)))
        if offsets in (-110,-55,0,55):
            for i,side in enumerate(SIDES):
                frame = cv2.imread(str(OUT/'images'/f'{row["pair"]}_{side}.png'))
                if offsets==0:
                    old_pixels = np.stack([ctx.xy[k][i] for k in ARM_IDS])
                    saved[side] = float(np.linalg.norm(xy[i,list(CHANNELS)]-old_pixels,axis=1).max())
                    model = project(ctx.cameras[i],ctx.transforms[i],ctx.initial_j[list(ARM_IDS)].numpy())
                    im = annotated(frame.copy(),old_pixels,model)
                    original.append(header(cv2.resize(im,(760,428),interpolation=cv2.INTER_AREA),
                                           f'cam{i+3} | cyan crosses: detector, circles: fitted joints'))
                vis = annotated(frame,xy[i,list(CHANNELS)])
                visual[(offsets,i)] = header(cv2.resize(vis,(416,234),interpolation=cv2.INTER_AREA),
                                            f'cam{i+3} | {row["relative_s"]:.2f} s')
    assert len(pred)==2*len(details) and all(np.isfinite(list(saved.values())))
    assets = dict(points=save('v004_09_detections_and_fit',np.hstack(original)),
          timeline=save('v004_09_motion_window',np.vstack([
                  np.hstack([visual[o,i] for o in (-110,-55,0,55)]) for i in range(2)])))
    write(RESULTS/'evidence/temporal.json',dict(rows=details,center_detector_max_difference_px=saved,
          detector=detector, frames_sha256=sha(RESULTS/'evidence/frames.json'),assets=assets,exit_status=0))
    print('Verified detector replay and measured',len(details),'stereo timestamps',flush=True)


if __name__=='__main__':
    main()
