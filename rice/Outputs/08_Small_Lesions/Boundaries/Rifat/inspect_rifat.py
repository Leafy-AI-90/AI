from pathlib import Path
import numpy as np,csv,hashlib,ast,json
from PIL import Image,ImageDraw
here=Path(__file__).resolve().parent
root=here.parents[2]
def read(f):return list(csv.DictReader(f.open(encoding='utf-8-sig')))
refs={r['id']:r for r in read(root/'03_Annotations/Rifat/manifest.csv')}
rows=[r for r in read(root/'04_Models/all95/additional.csv') if r['source']=='Rifat' and r['status']=='fit']
assert len(rows)==15
def info(r):
 uid=r['id'];meta=refs[uid];raw=root/'02_Sources/JournalData'/meta['original']
 assert hashlib.sha256(raw.read_bytes()).hexdigest()==meta['sha256']
 im=Image.open(raw).convert('RGB');w,h=im.size
 pts=np.array(ast.literal_eval(meta['crop_xy']))
 q=np.array(Image.open(root/r['mark']));ys,xs=np.nonzero(q)
 x,y=np.round((pts+np.array([(xs.max()+xs.min())/2,(ys.max()+ys.min())/2]))*np.array([w,h])/1000).astype(int)
 return uid,im,raw,int(x),int(y)
def contact(a,b):
 tile=400
 g=Image.new('RGB',(tile*3,(tile+18)*((b-a+2)//3)))
 d=ImageDraw.Draw(g)
 for j,r in enumerate(rows[a:b]):
  uid,im,raw,x,y=info(r)
  top=(j//3)*(tile+18);left=(j%3)*tile
  g.paste(im.crop((x-200,y-200,x+200,y+200)),(left,top));d.text((left+5,top+400),f'{uid} ({x},{y}) {im.size}')
  for k in range(0,400,20):
   length=5 if k%100 else 11
   for start in [0,399-length]:
    d.line((left+k,top+start,left+k,top+start+length),fill='cyan')
    d.line((left+start,top+k,left+start+length,top+k),fill='cyan')
  for u in range(20,400,20):
   for v in range(20,400,20):
    d.point((left+u,top+v),fill='cyan')
    if not u%100 and not v%100:d.line((left+u-2,top+v,left+u+2,top+v),fill='cyan')
 g.save(here/f'raw_{a}.png')
if __name__=='__main__':contact(0,9);contact(9,15)
