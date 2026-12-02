"""Rank archived panels by a few manually read extrema of the screenshot."""
from pathlib import Path
import json

import cv2
import numpy as np

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
WORK = ROOT / 'outputs/video003_v8h_5s'
SOURCE = ROOT / 'runs/2026-12-02_video003_v8h_5s'
# Display coordinates are approximate. Title spacing and header bottom set this transform.
SCALE, DX, DY = 1.40, -3.5, -3.5
# panel search window, axis, extreme and corresponding screenshot coordinate
MARKS = {
    'front head top': ((100, 310, 75, 170), 'y', 'min', 160),
    'side head top': ((565, 755, 75, 170), 'y', 'min', 168),
    'side nose tip': ((575, 750, 139, 164), 'x', 'min', 910),
    'front left image elbow': ((75, 320, 229, 276), 'x', 'min', 182),
    'front right image elbow': ((75, 320, 229, 276), 'x', 'max', 391),
    'side upper back': ((620, 775, 198, 232), 'x', 'max', 997),
    'side fingertips': ((540, 750, 275, 296), 'x', 'min', 844),
}


def main():
    frames = json.loads((SOURCE / 'evidence/frames.json').read_text())
    rows = []
    for f in frames:
        i = f['left']
        panel = WORK / f'b{i//20*20:04}/panels/v003_f{i:04}.jpg'
        gray = cv2.imread(str(panel), cv2.IMREAD_GRAYSCALE)
        predicted = {}
        for name, ((x0, x1, y0, y1), axis, extreme, _) in MARKS.items():
            ys, xs = np.where(gray[y0:y1, x0:x1] < 220)
            if not len(ys):
                break
            coords = xs + x0 if axis == 'x' else ys + y0
            value = coords.min() if extreme == 'min' else coords.max()
            predicted[name] = SCALE * value + (DX if axis == 'x' else DY)
        if len(predicted) == len(MARKS):
            errors = [predicted[k] - v[3] for k, v in MARKS.items()]
            rows.append(dict(**f, rms=float(np.sqrt(np.mean(np.square(errors)))), predicted=predicted))
    rows.sort(key=lambda r: r['rms'])
    result = dict(method='Manual screenshot contour coordinates, approximate display transform; not a pixel hash',
                  marks=MARKS, scale=SCALE, dx=DX, dy=DY, frames_checked=len(frames),
                  frames_with_all_extrema=len(rows), closest=rows[:10])
    (RUN / 'evidence/location.json').write_text(json.dumps(result, indent=2)+'\n')
    print([(r['left'], round(r['rms'],2)) for r in rows[:10]])


if __name__ == '__main__':
    main()
