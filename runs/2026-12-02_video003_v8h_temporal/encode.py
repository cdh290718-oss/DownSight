"""Encode and verify both rendered sequences against the source video timeline."""
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
PREVIEW = RUN.parent/'2026-12-02_video003_v8h_5s'
SRC = ROOT/'outputs/video003_v8h_5s'
OUT = ROOT/'outputs/video003_v8h_temporal'


def read(p):
    return json.loads(p.read_text())


def probe(ffdir,path):
    return json.loads(subprocess.check_output([str(ffdir/'ffprobe'),'-v','error','-select_streams','v:0',
          '-show_entries','stream=time_base,width,height,duration_ts:frame=pts','-of','json',str(path)]))


def encode(ffdir,name,paths,ticks,end):
    times = np.r_[ticks,end]
    durations = np.diff(np.rint(times*1e6/60000).astype(np.int64))
    manifest = OUT/(name+'.ffconcat')
    lines = ['ffconcat version 1.0']
    for p,dt in zip(paths,durations):
        lines.extend([f"file '{p.relative_to(OUT)}'",'option framerate 60000',f'duration {dt/1e6:.6f}'])
    manifest.write_text('\n'.join(lines)+'\n')
    temp = OUT/(name+'.encoding.mp4')
    cmd = [str(ffdir/'ffmpeg'),'-v','error','-y','-f','concat','-safe','0','-i',str(manifest),
           '-fps_mode','vfr','-enc_time_base','1:60000','-c:v','libopenh264','-pix_fmt','yuv420p','-bf','0',
           '-b:v','5M','-threads','2','-video_track_timescale','60000','-bsf:v',
           f"setts=duration='if(eq(N,{len(ticks)-1}),{end-ticks[-1]},DURATION)'",'-movflags','+faststart',str(temp)]
    subprocess.run(cmd,check=True)
    encoded = probe(ffdir,temp)
    assert [f['pts'] for f in encoded['frames']]==ticks.tolist()
    stream = encoded['streams'][0]
    assert stream['time_base']=='1/60000' and stream['duration_ts']==end
    subprocess.run([str(ffdir/'ffmpeg'),'-v','error','-xerror','-i',str(temp),'-fps_mode','passthrough',
                    '-enc_time_base','1:60000','-f','null','-'],check=True)
    dest = OUT/(name+'.mp4')
    temp.replace(dest)
    return dict(path=str(dest.relative_to(ROOT)),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                frames=len(ticks),stream=stream,pts_identical=True,decode_exit_status=0)


def main():
    ffdir = Path(read(ROOT/'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    source = probe(ffdir,SRC/'video003_v8h_first5s.mp4')
    ticks = np.array([f['pts'] for f in source['frames']])
    end = source['streams'][0]['duration_ts']
    assert source['streams'][0]['time_base']=='1/60000'
    assert list(ticks)==[r['pts_ticks'] for r in read(PREVIEW/'evidence/frames.json')]
    (OUT/'compare').mkdir(exist_ok=True)
    images,comparisons = [],[]
    for i in range(len(ticks)):
        filename = f'v003_f{i:04d}.jpg'
        new = OUT/'frames'/filename
        old = SRC/f'b{i//20*20:04d}'/'panels'/filename
        pair = []
        for label,path in [('Original',old),('Smoothed',new)]:
            im = cv2.imread(str(path))
            assert im.shape==(582,860,3)
            im[:34] = 42
            for x,view in [(0,'Front'),(430,'Side')]:
                cv2.putText(im,label+'  /  '+view,(x+15,23),cv2.FONT_HERSHEY_SIMPLEX,.55,
                            (246,246,246),1,cv2.LINE_AA)
            pair.append(im)
        dest = OUT/'compare'/filename
        assert cv2.imwrite(str(dest),np.vstack(pair),[cv2.IMWRITE_JPEG_QUALITY,94])
        images.append(new)
        comparisons.append(dest)
    results = dict(smooth=encode(ffdir,'video003_v8h_smoothed',images,ticks,end),
                   comparison=encode(ffdir,'video003_v8h_before_after',comparisons,ticks,end))
    (RUN/'evidence/video.json').write_text(json.dumps(results,indent=2)+'\n')
    thumb = cv2.imread(str(comparisons[len(comparisons)//2]))
    assert cv2.imwrite(str(RUN/'evidence/comparison.jpg'),thumb)


if __name__=='__main__':
    main()
