"""Rifat and candidate screening at higher resolution, using independent texture comparisons."""
from check import *
from PIL import ImageDraw
from scipy.ndimage import gaussian_filter,minimum_filter
from scipy.signal import correlate2d
from itertools import combinations
allrows=read(here/'checks.csv')
folder=out/'02_Sources/JournalData'
sources=sorted(list((folder/'Rifat').rglob('*.jpg')))
def transform(arr,no):
 return np.rot90(arr if no<4 else arr[:,::-1],no%4)
def one(path):
 with Image.open(path) as im:
  exif=im.getexif()
  date=str(exif.get_ifd(34665).get(36867,'')).strip('\x00 ')
  model=str(exif.get(272,'')).strip('\x00 ')
  im.draft('RGB',(180,180))
  x=np.asarray(ImageOps.exif_transpose(im).convert('RGB').resize((144,144),Image.Resampling.BILINEAR),np.uint8)
  return x,date,model
def unit(x):
 return x/(np.maximum(1.e-7,np.linalg.norm(x,axis=1,keepdims=True)))
def vectors(data):
 gray=(data[...,0]*.299+data[...,1]*.587+data[...,2]*.114).astype(np.float32)
 g=gray.reshape(len(gray),-1)
 small=gaussian_filter(gray,(0,.6,.6))
 smooth=gaussian_filter(gray,(0,2.,2.))
 # Cap sharp edges to reduce dependence on blade silhouette.
 detail=np.clip((small-smooth)/4.,-1,1).reshape(len(gray),-1)
 return unit(g-g.mean(axis=1,keepdims=True)),unit(detail-detail.mean(axis=1,keepdims=True))
def run():
 v=[one(root/r['path']) for r in allrows]
 first=len(v)
 names=[r['id'] for r in allrows]+[f.relative_to(folder).as_posix() for f in sources]
 for j,p in enumerate(sources):
  v.append(one(p))
  if j%300==0:print('decoded',j,flush=True)
 frame=np.stack([a for a,_,_ in v]);a,b=vectors(frame)
 refs={r['path']:r['id'] for r in read(folder/'images.csv')}
 status={r['id']:r['status'] for r in read(out/'05_Benchmark/photo_screen_split.csv')}
 assert len(sources)==1299 and sum(status.get(refs.get(k,'-'))=='screen' for k in names[first:])==894
 assert not set(t[1] for t in v[:first]) & set(t[1] for t in v[first:])
 assert not {p.stem.lower() for p in sources}&{Path(r['path']).stem.lower() for r in allrows}
 write(here/'rifat.csv',[dict(path=names[j],date_original=v[j][1],camera=v[j][2],id=refs.get(names[j]),status=status.get(refs.get(names[j],''),'other')) for j in range(first,len(v))])
 print('historical metadata',collections.Counter((e[1][:4],e[2]) for e in v[first:]))
 scores=[];sides=[]
 for code in range(8):
  f=np.stack([transform(im,code) for im in frame[:first]])
  x,y=vectors(f)
  scores.append(x@a.T);sides.append(y@b.T)
 coarse=np.stack(scores);detail=np.stack(sides)
 matrix=[];summ=[]
 for i,r in enumerate(allrows):
  coarse[:,i,i]=-2;detail[:,i,i]=-2
  for start,end,group in [(0,first,'within'),(first,len(v),'Rifat')]:
   best=coarse[:,i,start:end].max(0)
   high=detail[:,i,start:end].max(0)
   j=start+best.argmax();k=start+high.argmax()
   summ.append(dict(id=r['id'],group=group,shape_reference=names[j],shape_corr=float(best.max()),texture_reference=names[k],texture_corr=float(high.max())))
   for n in range(start,end):
    if n==i:continue
    s=int(coarse[:,i,n].argmax());f=int(detail[:,i,n].argmax())
    if n in [j,k] or coarse[s,i,n]>.90 or detail[f,i,n]>.50:
     matrix.append(dict(id=r['id'],reference=names[n],group=group,shape_corr=float(coarse[s,i,n]),shape_alignment=s,texture_corr=float(detail[f,i,n]),texture_alignment=f))
  # one visual comparison per candidate against silhouette, texture, closest prior healthy, nearest peer.
  idx_health=[h for h in range(first,len(v)) if status.get(refs[names[h]])=='screen' and '/Healthy/' in names[h]]
  assert len(idx_health)==420
  j=first+int(coarse[:,i,first:].max(0).argmax());k=first+int(detail[:,i,first:].max(0).argmax());l=idx_health[int(coarse[:,i,:][:,idx_health].max(0).argmax())]
  a1=int(detail[:,i,:first].max(0).argmax())
  if i%5==0:
   board=Image.new('RGB',(5*232,5*260),'white');draw=ImageDraw.Draw(board)
  for col,n in enumerate([i,j,k,l,a1]):
   s=0 if n==i else int((detail if col in (2,4) else coarse)[:,i,n].argmax())
   arr=frame[n] if n==i else transform(frame[n],s if s>=4 else -s%4)
   board.paste(Image.fromarray(arr).resize((230,230)),(232*col,260*(i%5)))
   draw.text((232*col+4,260*(i%5)+234),Path(names[n]).name,fill='black')
  if i%5==4 or i+1==first:board.save(here/('pairs_'+str(i//5)+'.jpg'),quality=91)
 write(here/'nearest.csv',summ);write(here/'aligned.csv',matrix)
 print('pairs',len(matrix),'maxima',max(s['shape_corr'] for s in summ if s['group']=='Rifat'),max(s['texture_corr'] for s in summ if s['group']=='Rifat'))
if __name__=='__main__':run()
