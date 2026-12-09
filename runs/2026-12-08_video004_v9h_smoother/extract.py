"""Pair the complete left stream with the nearest right capture on the device clock."""
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from paths_local import OUT, REFERENCE, SESSION, SIDES, WORK, read, sha, write
from frames import read_tool_binary, timestamps


def capture_stream(side, index, references):
    path = next((SESSION/'videos'/(side+'_lower')).glob('*_004.mp4'))
    csv = path.with_name(path.stem+'_时间戳.csv')
    video_hash, csv_hash = sha(path), sha(csv)
    assert video_hash == references['video_sha256'][index]
    assert csv_hash == references['csv_sha256'][index]
    ffprobe = Path(read_tool_binary()).with_name('ffprobe')
    info = json.loads(subprocess.check_output([
        ffprobe, '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=time_base,duration_ts,width,height:frame=pts', '-of', 'json', path]))
    stream = info['streams'][0]
    assert stream['time_base'] == '1/60000' and (stream['width'], stream['height']) == (1280, 720)
    pts = np.array([f['pts'] for f in info['frames']], dtype=np.int64)
    pts -= pts[0]
    clock = timestamps(csv)
    measured = len(clock)
    assert len(pts)-measured in (0, 1) and np.all(np.diff(pts) > 0)
    residual = np.max(abs((clock-clock[0])/1e7-pts[:measured]/60000))
    assert residual < .0001
    if len(pts) > measured:
        clock = np.r_[clock, clock[-1]+round((pts[-1]-pts[-2])*1e7/60000)]
    receipt = dict(eye=side, decoded=len(pts), csv=measured, extrapolated_tail=len(pts)-measured,
                   pts_delta_max_ms=float(1000*residual), duration_ticks=stream['duration_ts'],
                   video_sha256=video_hash, csv_sha256=csv_hash)
    return path, pts, clock, receipt


def main():
    cv2.setNumThreads(1)
    images = OUT/'images'
    images.mkdir(parents=True, exist_ok=True)
    (OUT/'evidence').mkdir(exist_ok=True)
    refs = read(REFERENCE/'evidence/sample_sources.json')
    streams = [capture_stream(side, i, refs) for i, side in enumerate(SIDES)]
    left, right = (record[2] for record in streams)
    ri = [int(np.argmin(abs(right-v))) for v in left]
    assert np.all(np.diff(ri) >= 0)
    ticks = streams[0][1]
    deltas = np.abs(left-right[ri])/1e4
    rows = [dict(pair=f'v004_f{i:04d}', pts_s=int(tick)/60000, pts_ticks=int(tick),
                 delta_ms=float(deltas[i]), views={side:dict(index_zero_based=index)
                   for side,index in zip(SIDES,(i,ri[i]))})
            for i,tick in enumerate(ticks)]
    print('Paired', len(rows), 'frames. Median/max ms:', np.median(deltas), max(deltas), flush=True)
    for side, (path, _, _, _) in zip(SIDES, streams):
        cap = cv2.VideoCapture(str(path))
        current = -1
        for row in rows:
            eye = row['views'][side]
            while current < eye['index_zero_based']:
                ok, image = cap.read()
                assert ok and image.shape == (720,1280,3)
                current += 1
            dest = images/f"{row['pair']}_{side}.png"
            assert cv2.imwrite(str(dest), image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            eye['frame'] = sha(dest)
        cap.release()
        print('Extracted', side, flush=True)
    manifest = OUT/'evidence/frames.json'
    write(manifest, rows)
    write(WORK/'source.json', dict(streams=[s[3] for s in streams],
          output_count=len(rows), distinct_right=len(set(ri)), pts_end_ticks=streams[0][3]['duration_ticks'],
          median_sync_ms=float(np.median(deltas)), max_sync_ms=float(max(deltas)),
          sync_p95_ms=float(np.percentile(deltas,95)), frame_manifest_sha256=sha(manifest), exit_status=0))


if __name__ == '__main__':
    main()
