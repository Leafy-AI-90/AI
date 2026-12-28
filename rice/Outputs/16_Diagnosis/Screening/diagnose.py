"""Read-only replay of model stages on all 894 photos, plus train-only negative source comparison."""
from pathlib import Path
import sys,time,csv,json,hashlib
from collections import Counter
import numpy as np
from PIL import Image,ImageOps
D=Path(__file__).resolve().parent
O=D.parents[1]
P=O/'15_Boundaries'
I=P/'Independent'
sys.path.insert(0,str(O/'11_Suppression/Engine'))
from infer import filtered,policy,read_image
sys.path[:0]=[str(I/'Healthy'),str(I/'Spatial')]
import veto as v
from spatial import refine
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(p,data):
 with p.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def counts(m):
 a=policy.regions(m)[1][1:]
 return int(a.max(initial=0)),int(a.sum()),int((a>=8).sum())
def paper(im):
 a=np.asarray(im.resize((128,128),Image.Resampling.BICUBIC)).astype(np.int16)
 return float(((a.min(2)>=220)&(np.ptp(a,axis=2)<=24)).mean())
def score(im,p,base):
 ids,n=v.components(p)
 row=dict(raw_largest=int(n.max()),raw_area=int(n.sum()),raw_components=int((n>=8).sum()),peak=float(p.max()),paper=paper(im),eligible=int(v.eligible(p,n)),blocked_area=int(n.max()>=48),blocked_total=int(n.sum()>64),blocked_peak=int(p.max()>=.999),forest_min='',forest_max='',forest_components=0,raw_veto=0)
 if row['eligible']:
  trees,cut=v.load()
  q=[float(v.region_scores(trees,x).mean()) for k,x in v.features(v.pooled_rgb(im),p,ids,n)]
  if q:row.update(forest_min=min(q),forest_max=max(q),forest_components=len(q),raw_veto=int(max(q)<cut))
 return row
def train():
 hh=read(P/'Training/logs/healthy.csv')
 source=np.load(O/'13_Hard_Negatives/Training/cache/train_teacher.npy',mmap_mode='r')
 extra=np.load(P/'Training/cache/extra_teacher.npy',mmap_mode='r')
 out=[]
 for i,r in enumerate(hh):
  path=O/r['photo']
  assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
  with Image.open(path) as src:im=(ImageOps.exif_transpose(src) if r['pool']=='extra' else src).convert('RGB')
  p=v.project(source[259+i] if i<132 else extra[i-132])
  out.append(dict(id=r['id'],source=r['source'],**score(im,p,None)))
 save(D/'training_healthy.csv',out)
 print('train',[(tag,len(g),sum(r['raw_largest']>=8 for r in g),sum(r['eligible'] for r in g),sum(r['raw_veto'] for r in g),sum(r['paper']>=.35 for r in g)) for tag in ['Islam','AACS'] for g in [[r for r in out if r['source']==tag]]],flush=True)
def screen():
 rows=read(O/'09_Reviewed/Benchmark/res512_screen.csv')
 assert len(rows)==894
 maps=[]
 for k in ['A','context','B']:
  f=P/'Maps'/f'{k}_screen.npy'
  meta=json.loads(f.with_suffix('.json').read_text())
  assert meta['ids']==[r['id'] for r in rows]
  with f.open('rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==meta['map_sha']
  maps.append(np.load(f,mmap_mode='r'))
 truth={(r['model'],r['id']):r for r in read(I/'Results/photos.csv')}
 allrows=[];masks=[];start=time.monotonic()
 for j,r in enumerate(rows):
  uid=r['id'];source=r['path'].split('/')[0];target=r['source_label']
  img=O/'02_Sources/JournalData'/r['path']
  im=read_image(img,'screen')
  a,c,b=(m[j] for m in maps)
  p=policy.project(a,128);ctx=policy.project(c,128)
  raw=p>=.90
  gate=policy.masks(a,a,c,128,['guard'])['guard']
  old,reason=filtered(a,c,im,128)
  item=score(im,p,old)
  veto=v.veto(im,a,c,new=b,base=old.copy())
  joint=np.zeros_like(old) if veto else refine(im,a,c,new=b,side=128,base=old.copy())
  largest,area,n=counts(old)
  jl,ja,jn=counts(joint)
  for tag,arr in [('A_filtered',(largest,area)),('combined',(jl,ja))]:
   rec=truth[tag,uid]
   assert arr==(int(rec['largest']),int(rec['pixels'])) and int(arr[0]>=8)==int(rec['flag']),uid
  if item['raw_area']==0:why='no_pixel'
  elif item['raw_largest']<8:why='under_8_total' if item['raw_area']<8 else 'fragmented'
  elif counts(gate)[0]<8:why='guard'
  elif largest<8:why=reason
  elif jl<8:why='forest'
  else:why='alert'
  y,x=np.unravel_index(p.argmax(),p.shape)
  ids,areas=policy.regions(old);areas[0]=0
  region=ids==areas.argmax() if largest else np.zeros_like(old)
  p512=a>=.90
  ln,an,_=counts(p512)
  g=counts(gate)[0]
  allrows.append(dict(id=uid,source=source,label=target,path=r['path'],stage=why,A_alert=int(largest>=8),combined_alert=int(jl>=8),A_largest=largest,A_area=area,A_regions=n,combined_largest=jl,combined_area=ja,guard_largest=g,guard_context=int(ctx.max()>=.5),guard_override=int(p.max()>=.99),context_peak=float(ctx.max()),context_at_largest=float(ctx[region].max(initial=0)) if largest else '',peak_x=x,peak_y=y,raw_native_largest=ln,raw_native_area=an,raw_native_peak=float(a.max()),reason=reason,**item))
  masks.append(np.stack((raw,old,joint)))
  if (j+1)%200==0:print(j+1,round(time.monotonic()-start,2),flush=True)
 save(D/'screen.csv',allrows)
 np.savez_compressed(D/'masks128.npz',ids=[r['id'] for r in rows],raw=np.array(masks)[:,0],incumbent=np.array(masks)[:,1],combined=np.array(masks)[:,2])
 for tag in ['Healthy','Blast']:
  g=[r for r in allrows if r['label']==tag]
  print(tag,Counter(r['stage'] for r in g),sum(r['paper']>=.35 for r in g),flush=True)
  for val in [1,0]:
   z=[r for r in g if r['A_alert']==val]
   print(val,len(z),'eligible',sum(r['eligible'] for r in z),'medians',[(k,round(float(np.median([r[k] for r in z])),6)) for k in ['peak','context_peak','raw_largest','raw_area']],flush=True)
if __name__=='__main__':
 screen()
 train()
