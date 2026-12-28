import csv
from PIL import Image,ImageOps,ImageDraw
from pathlib import Path
from collections import Counter
a=Path(__file__).resolve().parent
h=a.parent/'Historical'
rows=list(csv.DictReader((h/'roster.csv').open(encoding='utf-8-sig')))
assert len(rows)==477 and sum(r['kind']=='Healthy label' for r in rows)==218
for k,start in enumerate([0]+list(range(32,477,36))):
 end=(32 if k==0 else min(start+36,len(rows)))
 p=Image.new("RGB",(6*166,((end-start+5)//6)*177),"white")
 draw=ImageDraw.Draw(p)
 for j in range(start,end):
  r=rows[j]
  im=Image.open(h/r['link']).convert('RGB');im.thumbnail((164,157))
  x,y=(j-start)%6*166,(j-start)//6*177
  p.paste(im,(x,y));draw.text((x,y+157),str(j)+' '+r['id'],fill='black')
 p.save(a/('legacy_%d.jpg'%k),quality=90)
print(Counter((r['source'],r['M_role'],r['annotation']) for r in rows))


