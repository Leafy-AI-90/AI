from sheet import *
import re
def sid(p):return int(Path(p).stem.split('_')[-1])
def index():
 z=ZipFile(root/'02_Sources/JournalData/RiceSeg.zip')
 names={Path(n).stem.lower():n for n in z.namelist() if '/blast/' in n.lower() and n.lower().endswith('.jpg')}
 ps=files('Sethy')
 known={sid(r['id']) for r in ds().rows if r['source']=='RiceSeg' and r['label']=='Blast'}
 print(len(ps),len(names),len(known))
 return z,names,ps,known
def get(z,names,p):
 x=Image.open(p).convert('RGB')
 y=Image.open(io.BytesIO(z.read(names[p.stem.lower()]))).convert('L').point(lambda v:255 if v>127 else 0)
 return x,y
if __name__=='__main__':
 z,names,ps,known=index()
 w=126;h=w+14
 canvas=Image.new('RGB',(w*10,h*9));draw=ImageDraw.Draw(canvas)
 pp=[p for p in ps if p.stem.startswith('BLAST1_') and sid(p) not in known]
 for i,p in enumerate(pp):
  a,b=get(z,names,p)
  x=w*(i%10);y=h*(i//10)
  c=Image.composite(Image.new('RGB',a.size,'magenta'),a,b.point(lambda v:v//2))
  canvas.paste(c.resize((w,w)),(x,y));draw.text((x,y+w),str(sid(p))+'  '+str(int((np.asarray(b)>0).sum())))
 canvas.save(root/'07_Previews/Sethy_masks.jpg',quality=96)

