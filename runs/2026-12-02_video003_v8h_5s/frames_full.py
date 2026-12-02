import json
import subprocess
from pathlib import Path
import cv2
import numpy as np
from paths_local import OUT, ROOT, SESSION, SIDES, SOURCE, read, sha, write
from frames import timestamps, read_tool_binary

def main():
    manifest = []
    refs = read(ROOT/'runss/2026-12-02_video003_new_arms/evidence/sample_sources.json')
    streams = []
    for i,side in enumerate(SIDES):
        video = next((SESSION/'videos'/(side+'_lower')).glob('*_003.mp4'))
        csv = video.with_name(video.stem+'_时间戳.csv')
        assert sha(video)==refs['video_sha256'][i] and sha(csv)==refs['csv_sha256'][i]
        ticks = timestamps(csv)
        ffprobe = Path(read_tool_binary()).with_name('ffprobe')
        pts = np.array([float(x['best_effort_timestamp_time']) for x in json.loads(
            subprocess.check_output([str(ffprobe),'-v','error','-select_streams','v:0','-show_entries',
                                     'frame=best_effort_timestamp_time','-of','json',str(video)]))['frames']])
        assert len(pts)==len(ticks)+1 and np.all(np.diff(pts)>0)
        residual = np.max(abs((ticks-ticks[0])/1e7-(pts[:len(ticks)]-pts[0])))
        assert residual < .0001
        clock = np.r_[ticks,ticks[-1]+round((pts[-1]-pts[-2])*1e7)]
        streams.append((video,clock,pts))
        manifest.append(dict(eye=side,decoded=len(pts),csv=len(ticks),max_residual_ms=residual*1000,
                             tail='last measured clock plus final container PTS interval',
                             video_sha256=sha(video),csv_sha256=sha(csv)))
    t,rt = [s[1] for s in streams]
    t=t[streams[0][2]-streams[0][2][0] < 5.]
    ri=np.array([np.argmin(abs(rt-v)) for v in t])
    assert np.all(np.diff(ri)>=0)
    rows=[dict(pair=f'v003_f{i:04d}',pts_s=float(pts-streams[0][2][0]),delta_ms=float(abs(t[i]-rt[j])/1e4),
               views={side:dict(index_zero_based=int(index)) for side,index in zip(SIDES,(i,j))})
          for i,(pts,j) in enumerate(zip(streams[0][2],ri))]
    (OUT/'images').mkdir(exist_ok=True,parents=True)
    (OUT/'evidence').mkdir(exist_ok=True)
    for side,(video,clock,_) in zip(SIDES,streams):
        cap=cv2.VideoCapture(str(video))
        current=-1
        for row in rows:
            eye=row['views'][side]
            while current<eye['index_zero_based']:
                ok,im=cap.read()
                assert ok
                current+=1
            path=OUT/'images'/(row['pair']+'_'+side+'.png')
            assert cv2.imwrite(str(path),im)
            eye['frame']=sha(path)
        cap.release()
    write(OUT/'evidence/frames.json',rows)
    write(SOURCE/'evidence/sequence.json',dict(streams=manifest,output_count=len(rows),first_to_last_s=rows[-1]['pts_s'],requested_duration_s=5.,
          distinct_right=len(set(ri)),max_sync_ms=max(r['delta_ms'] for r in rows),median_sync_ms=float(np.median([r['delta_ms'] for r in rows])),
          sync_manifest_sha256=sha(OUT/'evidence/frames.json'),exit_status=0))

if __name__=='__main__':
    main()
