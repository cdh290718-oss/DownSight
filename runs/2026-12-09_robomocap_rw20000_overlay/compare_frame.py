"""Compare RW20000 and RWfull against a fixed official stereo reprojection."""

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw


RUN = Path(__file__).resolve().parent
PREDICTED_20000 = '#bcb3ff'


def load_overlay():
    path = RUN.parent / '2026-12-09_robomocap_joint_overlay/draw_overlay.py'
    spec = importlib.util.spec_from_file_location('previous_overlay', str(path))
    overlay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(overlay)
    return overlay


def rw20000_marker(draw, position):
    x, y = position
    corners = [(x,y-9),(x+9,y),(x,y+9),(x-9,y),(x,y-9)]
    draw.line(corners, fill='#201c39', width=5)
    draw.line(corners, fill=PREDICTED_20000, width=2)


def overlay_eye(overlay, canvas, source, eye, previous, new, keypoint_ids, names, x0):
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert digest == previous['image_sha256'] == new['image_sha256']
    width, height = previous['size']
    y0 = 134
    panel = (x0,y0,x0+overlay.PAIR_WIDTH,y0+overlay.PAIR_HEIGHT)
    with Image.open(source) as image:
        assert image.size == (width,height)
        canvas.paste(image.convert('RGB').resize((overlay.PAIR_WIDTH,overlay.PAIR_HEIGHT), Image.Resampling.LANCZOS),
                     (x0,y0))
    draw = ImageDraw.Draw(canvas)
    plotted = []
    distances = {}

    def display(point):
        return x0+point[0]*overlay.PAIR_WIDTH/width,y0+point[1]*overlay.PAIR_HEIGHT/height

    for row, index, name in zip(previous['points'], keypoint_ids, names):
        assert name == row['name'] and row['reference_in_frame']
        gt = row['reference_xy']
        rwfull = row['predicted_xy']
        rw20000 = new['xy'][index]
        distances[name] = dict(rwfull_px=math.dist(rwfull,gt), rw20000_px=math.dist(rw20000,gt))
        assert abs(distances[name]['rwfull_px'] - row['pixel_distance']) < 1e-9
        visible = lambda p: 0 <= p[0] < width and 0 <= p[1] < height
        gp = display(gt)
        rp = display(rwfull) if visible(rwfull) else None
        rw20000_position = display(rw20000) if visible(rw20000) else None
        for point, color in ((rp, '#de987a'), (rw20000_position, '#d5ccff')):
            if point is not None:
                draw.line((*gp,*point), fill='#16171f', width=4)
                draw.line((*gp,*point), fill=color, width=2)
        plotted.append((name, gp, rp, rw20000_position))

    reserved = []
    for _, *positions in plotted:
        for x, y in filter(None, positions):
            reserved.append((x-9, y-9, x+9, y+9))
    label_font = overlay.font(15)
    for name, gp, _, _ in plotted:
        overlay.label(draw,name,gp,panel,reserved,label_font)
    for _, gp, rp, rw20000_position in plotted:
        overlay.marker(draw,gp,True)
        if rp is not None:
            overlay.marker(draw,rp,False)
        if rw20000_position is not None:
            rw20000_marker(draw,rw20000_position)
    draw.rectangle((x0-1,y0-1,panel[2],panel[3]), outline='#43525c', width=1)
    draw.text((x0,y0-33),f'{eye.title()} eye',font=overlay.font(22,True),fill='#eff6fa')
    return distances


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('previous_projection', 'predictions', 'images', 'image_output', 'summary_output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    previous = json.loads(args.previous_projection.read_text(encoding='utf-8'))
    new = json.loads(args.predictions.read_text(encoding='utf-8'))
    assert previous['pair'] == new['pair'] and previous['detector_checkpoint_sha256'] == new['rwfull_sha256']
    indices = [new['native_ids'].index(i) for i in previous['native_keypoint_ids']]
    names = [row['name'] for row in previous['views']['left']['points']]
    assert len(indices) == len(set(indices)) == len(names) == 12
    overlay = load_overlay()
    canvas = Image.new('RGB',(2152,758),'#151f26')
    draw = ImageDraw.Draw(canvas)
    draw.text((22,14),'RoboMoCap  |  RW20000 and RWfull on the same stereo frame',
              font=overlay.font(31,True),fill='#eff6fa')
    draw.text((22,64),f"DR03 / session_007   ·   Frame {previous['source_frame'][0]:04d}   ·   "
              f"Mocap {previous['time_mocap_s']:.3f} s   ·   12 body joints per eye",
              font=overlay.font(20),fill='#b7c7d1')
    for x,title,kind in ((1200,'Official SMPL-X','gt'),(1540,'Sapiens2 RWfull','rwfull'),
                         (1840,'Sapiens2 RW20000','rw20000')):
        if kind == 'rw20000':
            rw20000_marker(draw,(x,75))
        else:
            overlay.marker(draw,(x,75),kind == 'gt')
        draw.text((x+16,62),title,font=overlay.font(19),fill='#f0f6fa')
    eyes = {}
    for eye,x in (('left',22),('right',1090)):
        source = args.images / (new['pair'] + '_' + eye + '.png')
        eyes[eye] = overlay_eye(overlay,canvas,source,eye,previous['views'][eye],new['views'][eye],indices,names,x)
    draw.text((22,730),'Links run from the official projection to each detection. L/R refer to the wearer.  '
              'RGB source: RoboMoCap (Deshmukh et al.), CC BY 4.0.',
              font=overlay.font(15),fill='#b7c7d1')
    with args.image_output.open('xb') as dst:
        canvas.save(dst,format='PNG')
    pairs = [value for joints in eyes.values() for value in joints.values()]
    result = dict(pair=new['pair'], time_mocap_s=previous['time_mocap_s'], reference=previous['reference'],
                  joints_per_eye=len(names), projection_count=len(pairs),
                  source_image_sha256={eye: new['views'][eye]['image_sha256'] for eye in eyes},
                  rw20000_checkpoint_sha256=new['rw20000_sha256'], rwfull_checkpoint_sha256=new['rwfull_sha256'],
                  mean_px={name:mean(p[name+'_px'] for p in pairs) for name in ('rwfull','rw20000')},
                  improved_count=sum(p['rw20000_px']<p['rwfull_px'] for p in pairs), eyes=eyes,
                  figure_sha256=hashlib.sha256(args.image_output.read_bytes()).hexdigest())
    with args.summary_output.open('x',encoding='utf-8') as dst:
        json.dump(result,dst,indent=2)
        dst.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
