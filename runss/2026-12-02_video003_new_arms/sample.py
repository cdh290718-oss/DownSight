import cv2
import numpy as np
from paths_local import OLD, OUT, RUN, SIDES, read, sha, write
from frames import SESSION, timestamps

sources = [next((SESSION/'videos'/(s+'_lower')).glob('*_003.mp4')) for s in SIDES]
csvs = [p.with_name(p.stem+'_时间戳.csv') for p in sources]
clocks = list(map(timestamps, csvs))
start = max(t[0] for t in clocks)
stop = min(t[-1] for t in clocks)
old = [r for r in read(OLD/'2026-11-27_video34_uniform_v5/evidence/frames.json') if r['clip']==3]
mid = next(r for r in read(OLD/'2026-11-25_realvideo4_dv3/evidence/frames.json') if r['pair']=='clip003')
used = {s:{r['views'][s]['index_zero_based'] for r in old} | {mid['views'][s]['frame_one_based']-1} for s in SIDES}
rows = []
for i in range(1,5):
    target = start + (stop-start)*i/5
    left = int(np.argmin(abs(clocks[0]-target)))
    right = int(np.argmin(abs(clocks[1]-clocks[0][left])))
    key = f'v003_new{i:02d}'
    row = dict(pair=key, fraction=i/5, relative_s=float((clocks[0][left]-start)/1e7),
               delta_ms=float(abs(clocks[0][left]-clocks[1][right])/1e4),views={})
    for side,idx,source in zip(SIDES,(left,right),sources):
        assert idx not in used[side]
        cap = cv2.VideoCapture(str(source))
        cap.set(cv2.CAP_PROP_POS_FRAMES,idx)
        ok,im = cap.read()
        assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES)==idx+1
        cap.release()
        path = OUT/'images'/f'{key}_{side}.png'
        assert cv2.imwrite(str(path),im)
        row['views'][side]=dict(index_zero_based=idx,frame=sha(path))
    rows.append(row)
write(RUN/'evidence/frames.json',rows)
write(RUN/'evidence/sample_sources.json',dict(video_sha256=list(map(sha,sources)),csv_sha256=list(map(sha,csvs)),excluded={s:sorted(v) for s,v in used.items()},exit_status=0))
