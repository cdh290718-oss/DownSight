"""Make the hand comparison easier to inspect without resizing the projection."""
from pathlib import Path

from PIL import Image, ImageDraw

from egosmplx_pipeline.io import sha, write

RUN = Path(__file__).resolve().parent
source = RUN/'assets/v003_07_anchor_mesh.jpg'
with Image.open(source) as image:
    assert image.size==(2560,2328)
    labels = ['Original D v3', 'Previous result', 'Original retained']
    width,height = 460,260
    montage = Image.new('RGB',(2*width,3*(height+30)),(25,27,31))
    draw = ImageDraw.Draw(montage)
    for row,label in enumerate(labels):
        for view in range(2):
            x = view*1280+(380 if view==0 else 260)
            y = row*776+115
            position = (view*width,row*(height+30))
            montage.paste(image.crop((x,y,x+width,y+height)),(position[0],position[1]+30))
            draw.text((position[0]+9,position[1]+8),f'cam{3+view} | {label}',fill='white')
    output = RUN/'assets/v003_07_hands.jpg'
    montage.save(output,quality=94)
    write(RUN/'evidence/hand_crop.json',dict(source=source.name,source_sha256=sha(source),
                                          image=output.name,sha256=sha(output),exit_status=0))
