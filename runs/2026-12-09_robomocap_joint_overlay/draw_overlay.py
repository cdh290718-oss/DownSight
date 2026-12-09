"""Plot paired pixel coordinates on the original RoboMoCap fisheye images."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OFFICIAL = '#57f4d3'
PREDICTED = '#ffa271'
SHADOW = '#10171c'
PAIR_WIDTH = 1040
PAIR_HEIGHT = 585


def font(size, bold=False):
    matplotlib = Path(importlib.util.find_spec('matplotlib').origin).parent
    variant = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    return ImageFont.truetype(str(matplotlib / 'mpl-data/fonts/ttf' / variant), size)


def marker(draw, position, official):
    x, y = position
    if official:
        bounds = (x-6, y-6, x+6, y+6)
        draw.ellipse(bounds, fill=OFFICIAL, outline=SHADOW, width=1)
        return
    for line in ((x-7, y-7, x+7, y+7), (x-7, y+7, x+7, y-7)):
        draw.line(line, fill=SHADOW, width=5)
        draw.line(line, fill=PREDICTED, width=3)


def overlaps(a, b):
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def label(draw, name, position, panel, reserved, text_font):
    x, y = position
    text = name.replace('_', ' ')
    width = int(draw.textlength(text, font=text_font)) + 13
    height = 26
    offsets = ((12, -27), (12, 8), (-width-12, -27), (-width-12, 8),
               (12, -52), (12, 32), (-width-12, -52), (-width-12, 32),
               (12, -78), (12, 58), (-width-20, -78), (-width-20, 58),
               (45, -45), (45, 20), (-width-45, -45), (-width-45, 20))
    for dx, dy in offsets:
        x0 = max(panel[0] + 4, min(panel[2] - width - 4, x + dx))
        y0 = max(panel[1] + 4, min(panel[3] - height - 4, y + dy))
        box = (x0, y0, x0 + width, y0 + height)
        if any(overlaps(box, old) for old in reserved):
            continue
        near = (max(box[0], min(box[2], x)), max(box[1], min(box[3], y)))
        draw.line((x, y, *near), fill='#cad5e0', width=1)
        draw.rounded_rectangle(box, radius=5, fill='#1b2630')
        draw.text((x0 + 6, y0 + 4), text, font=text_font, fill='#f5fbff')
        reserved.append(box)
        return
    raise ValueError(f'Could not place the joint label {name}')


def draw_eye(canvas, image_path, evidence, side, x, y):
    if hashlib.sha256(image_path.read_bytes()).hexdigest() != evidence['image_sha256']:
        raise ValueError(f'Source frame hash differs for {side} eye')
    with Image.open(image_path) as raw:
        assert list(raw.size) == evidence['size']
        image = raw.convert('RGB').resize((PAIR_WIDTH, PAIR_HEIGHT), Image.Resampling.LANCZOS)
    panel = (x, y, x + PAIR_WIDTH, y + PAIR_HEIGHT)
    canvas.paste(image, (x, y))
    draw = ImageDraw.Draw(canvas)
    scaled = []
    for row in evidence['points']:
        width, height = evidence['size']
        reference = (x + row['reference_xy'][0]*PAIR_WIDTH/width,
                     y + row['reference_xy'][1]*PAIR_HEIGHT/height)
        predicted = (x + row['predicted_xy'][0]*PAIR_WIDTH/width,
                     y + row['predicted_xy'][1]*PAIR_HEIGHT/height)
        if row['reference_in_frame'] and row['prediction_in_frame']:
            draw.line((*reference, *predicted), fill=SHADOW, width=4)
            draw.line((*reference, *predicted), fill='#e7edf2', width=2)
        scaled.append((row, reference, predicted))
    reserved = []
    for row, reference, predicted in scaled:
        for key, at in (('reference_in_frame', reference), ('prediction_in_frame', predicted)):
            if row[key]:
                reserved.append((at[0]-9, at[1]-9, at[0]+9, at[1]+9))
    text_font = font(15)
    for row, reference, predicted in scaled:
        if row['reference_in_frame']:
            label(draw, row['name'], reference, panel, reserved, text_font)
    for row, reference, predicted in scaled:
        if row['reference_in_frame']:
            marker(draw, reference, True)
        if row['prediction_in_frame']:
            marker(draw, predicted, False)
    draw.rectangle((x-1, y-1, x+PAIR_WIDTH, y+PAIR_HEIGHT), outline='#43525c', width=1)
    draw.text((x, y-34), f'{side.title()} eye', font=font(22, True), fill='#eff6fa')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('images', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = json.loads(args.evidence.read_text(encoding='utf-8'))
    canvas = Image.new('RGB', (2152, 758), '#151f26')
    draw = ImageDraw.Draw(canvas)
    draw.text((22, 16), 'RoboMoCap  |  Official projection and automatic detections',
              font=font(33, True), fill='#eff6fa')
    draw.text((22, 64), f"DR03 / session_007   ·   Frame {data['source_frame'][0]:04d}   ·   "
              f"Mocap {data['time_mocap_s']:.3f} s   ·   12 body joints per view",
              font=font(20), fill='#b7c7d1')
    for x, is_reference, title in ((1287, True, 'Official SMPL-X projected'),
                                   (1665, False, 'Sapiens2 image detection')):
        marker(draw, (x, 75), is_reference)
        draw.text((x + 19, 62), title, font=font(20), fill='#f0f6fa')
    for side, x in (('left', 22), ('right', 1090)):
        path = args.images / (data['pair'] + '_' + side + '.png')
        draw_eye(canvas, path, data['views'][side], side, x, 136)
    draw.text((22, 731), 'White links connect the same joint. L/R labels refer to the wearer.  '
              'RGB source: RoboMoCap (Deshmukh et al.), CC BY 4.0.',
              font=font(15), fill='#b7c7d1')
    with args.output.open('xb') as stream:
        canvas.save(stream, format='PNG')


if __name__ == '__main__':
    main()
