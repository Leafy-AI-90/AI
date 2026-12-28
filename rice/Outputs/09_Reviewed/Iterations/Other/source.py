from pathlib import Path
import numpy as np,csv,hashlib,json
from PIL import Image,ImageDraw
here=Path(__file__).resolve().parent
root=here.parents[2];src=root/'08_Small_Lesions/Boundaries'
def read(f):return list(csv.DictReader(f.open(encoding='utf-8-sig',newline='')))
refs={r['id']:r for r in read(src/'verification.csv')}
rows=[r for r in read(Path.home()/'Downloads/Leafy_review_decisions.csv') if r['id'].startswith(('Rifat','BD')) and r['reviewer_note']]
assert len(rows)==7
def load(row):
 u=row['id'];r=refs[u]
 pm=src/r['mask'];assert hashlib.sha256(pm.read_bytes()).hexdigest()==row['mask_sha256']
 m=Image.open(pm);im=Image.open(src/r['image']).convert('RGB')
 l,t,x,y=m.getbbox()
 cx=(l+x)//2;cy=(t+y)//2
 if u=='Rifat0656':cy+=220;cx-=85
 size=600 if u.startswith('Rifat') and u!='Rifat0676' else (100 if u.startswith('Rifat') else 60)
 box=(cx-size//2,cy-size//2,cx+size//2,cy+size//2)
 return u,im,m,box,size
def gallery(final=False):
 g=Image.new('RGB',(1200,4*625))
 d=ImageDraw.Draw(g)
 for i,row in enumerate(rows):
  u,im,m,b,s=load(row)
  if final:m=Image.open(here/'masks'/(u+'.png'))
  a=im.crop(b).resize((600,600),Image.Resampling.NEAREST)
  arr=np.array(a)
  from scipy.ndimage import binary_erosion
  ma=np.array(m.crop(b).resize((600,600),Image.Resampling.NEAREST))>0
  arr[ma^binary_erosion(ma)]=[0,255,255]
  x=(i%2)*600;y=(i//2)*625
  g.paste(Image.fromarray(arr),(x,y));d.text((x+3,y+602),f'{u} offset {b} side {s}')
  if not final:
   for k in range(0,600,20):
    for j in range(0,600,20):
     d.point((x+k,y+j),fill='cyan')
     if not k%100 and not j%100:d.line((x+k-3,y+j,x+k+3,y+j),fill='cyan')
 g.save('after.png' if final else 'before.png')
if __name__=='__main__':gallery()
