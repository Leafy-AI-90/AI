from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageOps
import csv,os,hashlib
root=Path(__file__).resolve().parents[1]
src=root/'NewSources'
with (src/'candidates.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
for ii in range(0,len(rows),8):
 c=Image.new('RGB',(1600,2*438),'#e5e9e5');g=ImageDraw.Draw(c)
 for i,q in enumerate(rows[ii:ii+8]):
  x=i%4*400;y=i//4*438
  p=src/q['path']
  assert hashlib.sha256(p.read_bytes()).hexdigest()==q['sha256']
  with Image.open(p) as im:
   pic=ImageOps.exif_transpose(im).convert('RGB')
   pic.thumbnail((392,392),Image.Resampling.LANCZOS)
   c.paste(pic,(x+(400-pic.width)//2,y+(400-pic.height)//2))
  g.text((x+12,y+402),q['id'],fill='#20402e',font=ImageFont.truetype(os.environ['windir']+'/Fonts/segoeuib.ttf',21))
 c.save(root/'Tools'/f'Proof{ii}.jpg',quality=96)
