from pair_sethy import *
def eligible(d):
 data=[r for r in d.csv('runs/rice/pairs.csv') if r['source_label']=='Blast']
 known={r['id'] for r in d.rows}
 exclude={r['group_id'] for r in data if r['pair'] in known or r['split']!='train'}|{'203'}
 taken=set()
 for r in data:
  gid=r['group_id']
  if gid in taken|exclude or r['usable']!='True' or r['mask_area_conflict']!='False' or r['duplicate_file']!='False':continue
  taken.add(gid);yield r
def load_pair(r):
 f=Path(r['pair']);p=root/'02_Sources/JournalData/Sethy'/f
 assert digest(p.read_bytes())==r['sha256']
 x=Image.open(p).convert('RGB');y=Image.open(root/'02_Sources/JournalData/RiceSeg'/f).convert('L').point(lambda v:255 if v>127 else 0)
 assert x.size==y.size and abs(np.mean(np.asarray(y)>0)-float(r['fraction']))<.0001
 return x,y
if __name__=='__main__':
 pool=list(eligible(ds()));print(len(pool))
 w=132;h=w+14
 canvas=Image.new('RGB',(w*9,h*((len(pool)+8)//9)));draw=ImageDraw.Draw(canvas)
 for i,r in enumerate(pool):
  a,b=load_pair(r)
  x=w*(i%9);y=h*(i//9)
  c=Image.composite(Image.new('RGB',a.size,'magenta'),a,b.point(lambda v:v//2))
  canvas.paste(c.resize((w,w)),(x,y));draw.text((x,y+w),str(sid(r['pair']))+'  '+r['pair'][6:12])
 canvas.save(root/'07_Previews/eligible.jpg',quality=96)

