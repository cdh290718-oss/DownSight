"""Encode exactly the source display times in a five-second H.264 track."""
import json
import subprocess
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from paths_local import ROOT, SOURCE, WORK, read, sha, write

def main():
    rows = read(WORK/'all/evidence/frames.json')
    ffdir = Path(read(ROOT/'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    ticks = [round(r['pts_s']*60000) for r in rows]
    end = 5*60000
    duration = np.diff(ticks+[end])
    # ffconcat stores durations in microseconds. Round absolute timestamps first
    # to keep accumulated rounding from shifting a later frame by a video tick.
    microseconds = np.rint(np.array(ticks+[end]) * 1e6 / 60000).astype(np.int64)
    durations_us = np.diff(microseconds)
    assert ticks[0]==0 and min(duration)>0
    lines = ['ffconcat version 1.0']
    decisions = []
    preview = []
    for i,(row,dt_us) in enumerate(zip(rows,durations_us)):
        path = WORK/f'b{i//20*20:04d}'/'panels'/(row['pair']+'.jpg')
        d = read(path.with_suffix('.json'))
        assert d['frame']==row['pair'] and sha(path)==d['image_sha256']
        rel = path.relative_to(WORK)
        lines.extend([f"file '{rel}'",'option framerate 60000',f'duration {dt_us/1e6:.6f}'])
        decisions.append(dict(left=i,right=row['views']['right']['index_zero_based'],chosen=d['choice'],
                              matched_hands=d['matched_hands'],pts_ticks=ticks[i]))
        if i in [0,len(rows)//2,len(rows)-1]:
            preview.append(cv2.resize(cv2.imread(str(path)),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA))
    manifest = WORK/'sequence.ffconcat'
    manifest.write_text('\n'.join(lines)+'\n')
    path = WORK/'video003_v8h_first5s.mp4'
    temp = path.with_suffix('.encoding.mp4')
    subprocess.run([str(ffdir/'ffmpeg'),'-v','error','-y','-f','concat','-safe','0','-i',str(manifest),
                    '-fps_mode','vfr','-enc_time_base','1:60000','-c:v','libopenh264','-b:v','4M',
                    '-pix_fmt','yuv420p','-bf','0','-threads','2','-video_track_timescale','60000',
                    '-bsf:v',f"setts=duration='if(eq(N,{len(rows)-1}),{duration[-1]},DURATION)'",
                    '-movflags','+faststart',str(temp)],check=True)
    probe = json.loads(subprocess.check_output([str(ffdir/'ffprobe'),'-v','error','-select_streams','v:0',
            '-show_entries','stream=time_base,codec_name,duration_ts,width,height:frame=pts,pkt_duration',
            '-of','json',str(temp)]))
    assert [f['pts'] for f in probe['frames']]==ticks and probe['streams'][0]['duration_ts']==end
    assert probe['streams'][0]['time_base']=='1/60000'
    subprocess.run([str(ffdir/'ffmpeg'),'-v','error','-xerror','-i',str(temp),'-fps_mode','passthrough',
                    '-enc_time_base','1:60000','-f','null','-'],check=True)
    temp.replace(path)
    assert cv2.imwrite(str(SOURCE/'evidence/preview.jpg'),np.hstack(preview))
    write(SOURCE/'evidence/frames.json',decisions)
    write(SOURCE/'evidence/encoded.json',dict(file=str(path.relative_to(ROOT)),sha256=sha(path),
          size_bytes=path.stat().st_size,frames=len(rows),stream=probe['streams'][0],
          fallback=sum(d['chosen'] is None for d in decisions),hands=dict(Counter(len(d['matched_hands']) for d in decisions)),
          full_decoding_exit_status=0,pts_verified=True))
    print('Verified',path.name,len(rows),flush=True)

if __name__=='__main__':
    main()
