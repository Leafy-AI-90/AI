"""Offline archive reader, never runs embedded code."""
from pathlib import Path
from zipfile import ZipFile
import io, csv, hashlib
from PIL import Image, ImageDraw, ImageFont
import numpy as np
ROOT=Path(__file__).resolve().parent
SOURCE=Path.home()/'Downloads'/'Files.zip'
FONT=ImageFont.truetype('arial.ttf',14)
def read():
    with ZipFile(SOURCE) as outer:
        for name in sorted(outer.namelist()):
            if not name.startswith("BoxesSmall") or not name.endswith(".zip"):continue
            with ZipFile(io.BytesIO(outer.read(name))) as z:
                for r in csv.DictReader(io.StringIO(z.read(name[:-4]+'.csv').decode('utf-8-sig'), newline=None)):
                    blob=z.read(r['file'])
                    assert hashlib.sha256(blob).hexdigest()==r['compact_sha256']
                    im=Image.open(io.BytesIO(blob))
                    assert im.size==(int(r['width']),int(r['height']))
                    r['orientation']=im.getexif().get(274,1)
                    r['part']=name
                    boxes=[]
                    for line in z.read(r['box_file']).decode().strip().splitlines():
                        c,x,y,w,h=map(float,line.split())
                        assert c==0 and w>0 and h>0 and min(x-w/2,y-h/2)>=-1e-5 and max(x+w/2,y+h/2)<=1.00001
                        boxes.append((max(0,int((x-w/2)*im.width)),max(0,int((y-h/2)*im.height)),min(im.width,int(np.ceil((x+w/2)*im.width))),min(im.height,int(np.ceil((y+h/2)*im.height)))))
                    assert len(boxes)==int(r['boxes'])
                    yield r,im.convert('RGB'),boxes,blob

if __name__=='__main__':
    sheet=Image.new("RGB",(6*230,5*246),'#222222')
    d=ImageDraw.Draw(sheet)
    for i,(r,im,boxes,blob) in enumerate(read()):
        if i%44:continue
        k=i//44
        if k>=30:break
        draw=ImageDraw.Draw(im)
        for b in boxes:draw.rectangle(b,outline='cyan')
        im.thumbnail((228,226))
        x,y=k%6*230,k//6*246
        sheet.paste(im,(x,y))
        d.text((x,y+226),r['id']+' '+r['boxes'],font=FONT,fill="white")
    sheet.save('sample.jpg',quality=94)
