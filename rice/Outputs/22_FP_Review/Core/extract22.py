from pathlib import Path
import sys,os,hashlib
core=Path(__file__).resolve().parent
sys.path.insert(0,str(core.parents[1]/'21_Joint_Challenge/Benchmark'))
from control21 import *
from PIL import ImageDraw,ImageFont
from scipy import ndimage as nd
for p in ['Masks','Sheets','Batches']: (core/p).mkdir(exist_ok=True)
def font(n):return ImageFont.truetype(os.environ['WINDIR']+'/Fonts/segoeuib.ttf',n)
def main():
 rr=read(out/'21_Joint_Challenge/Supplement/photos.csv')
 photos=sorted([r for r in rr if r['group']=='screen' and r['label']=='Healthy' and r['joint_veto']=='1'],key=lambda v:v['id'])
 assert len(photos)==len(set(r['id'] for r in photos))==108
 inputs,load=s.data('screen')
 ids=[r['id'] for r in inputs]
 a=np.load(ref.study/'Maps/A_screen.npy',mmap_mode='r')
 c=np.load(ref.study/'Maps/context_screen.npy',mmap_mode='r')
 for key in ['A','context']:
  assert jsonfile(ref.study/f'Maps/{key}_screen.json')['ids']==ids
 fusion,_=s.runner()
 def one(arg):
  ordinal,r=arg
  uid=r['id'];j=ids.index(uid);im=load(inputs[j])
  assert s.digest(im)==r['rgb_sha']
  p=fusion.candidate.filtered(a[j],c[j],im,128)[0]
  lab,n=nd.label(p,np.ones((3,3),bool))
  sizes=np.bincount(lab.ravel())
  objects=[(k,b) for k,b in enumerate(nd.find_objects(lab),1) if sizes[k]>=8]
  objects.sort(key=lambda v:(-int(sizes[v[0]]),v[1][0].start,v[1][1].start,v[0]))
  assert objects
  trig='Masks/'+uid+'.png'
  Image.fromarray(np.isin(lab,[v[0] for v in objects]).astype('uint8')*255).save(core/trig)
  src=os.path.relpath(out/'02_Sources/JournalData'/inputs[j]['path'],core).replace('\\','/')
  W,H=im.size
  rows=[]
  for no,(k,(y,x)) in enumerate(objects,1):
   rid=uid+'-R'+str(no).zfill(2)
   x0=x.start*W//128;x1=(x.stop*W+127)//128;y0=y.start*H//128;y1=(y.stop*H+127)//128
   mask=(lab==k)
   peak=a[j][mask.repeat(4,0).repeat(4,1)].max()
   name=f'Sheets/{rid}.jpg'
   rows.append(dict(image_id=uid,region_id=rid,ordinal=ordinal,image=src,trigger=trig,x0=x0,y0=y0,x1=x1,y1=y1,area=int(sizes[k]),peak=float(peak),sheet=name,width=W,height=H,grid_x0=x.start,grid_y0=y.start,grid_x1=x.stop,grid_y1=y.stop))
   size=min(max(W,H),max(30*max(W,H)//128,round(2.1*max(x1-x0,y1-y0))))
   size=min(W,H,size) if max(x1-x0,y1-y0)<=min(W,H) else size
   xx=max(0,min(W-size,(x0+x1-size)//2));yy=max(0,min(H-size,(y0+y1-size)//2))
   box=(xx,yy,xx+size,yy+size)
   crop=im.crop(box).resize((440,440),Image.Resampling.LANCZOS)
   whole=im.copy();whole.thumbnail((440,440),Image.Resampling.LANCZOS)
   draw=ImageDraw.Draw(whole)
   draw.rectangle([xx*whole.width/W,yy*whole.height/H,(xx+size)*whole.width/W,(yy+size)*whole.height/H],outline='#fcdf39',width=3)
   overlay=np.asarray(crop).copy()
   support=np.asarray(Image.fromarray(mask).resize((440,440),Image.Resampling.NEAREST,box=(128*xx/W,128*yy/H,min(128,128*(xx+size)/W),min(128,128*(yy+size)/H))))
   border=support&~nd.binary_erosion(support,iterations=3)
   overlay[border]=[242,35,113]
   card=Image.new('RGB',(1352,501),'#142e2b');d=ImageDraw.Draw(card)
   card.paste(whole,(8+(440-whole.width)//2,53+(440-whole.height)//2))
   card.paste(crop,(456,53));card.paste(Image.fromarray(overlay),(904,53))
   d.text((12,10),f'{ordinal:03}    {rid}',font=font(25),fill='white')
   d.text((456,12),'Original detail',font=font(22),fill='white')
   d.text((904,12),f'Trigger  ·  {sizes[k]} px  ·  A {peak:.4f}',font=font(22),fill='white')
   card.save(core/name,quality=95)
  return rows
 with ThreadPoolExecutor(4) as ex:groups=list(ex.map(one,enumerate(photos,1)))
 rows=sum(groups,[])
 savecsv(core/'regions.csv',rows)
 print(len(rows),'regions',flush=True)
 for i in range(9):
  sub=sum(groups[i*12:i*12+12],[])
  canvas=Image.new('RGB',(2112,392*((len(sub)+1)//2)),'#d8e6df')
  for idx,r in enumerate(sub):
   with Image.open(core/r['sheet']) as im:canvas.paste(im.resize((1052,389),Image.Resampling.LANCZOS),((idx%2)*1056,(idx//2)*392))
  canvas.save(core/f'Batches/{i+1:02}.jpg',quality=94)
  print(i+1,len(sub),flush=True)
if __name__=='__main__':main()
