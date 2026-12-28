"""Set folds at original level. Preserve the 30 legacy development originals."""
from pathlib import Path
from zipfile import ZipFile
import csv,json,sys,random,hashlib,time,io
import numpy as np
from PIL import Image,ImageOps
from scipy.ndimage import label
from scipy.sparse.csgraph import connected_components
here=Path(__file__).resolve().parent
O=here.parents[1]
cache=here/'cache'
logs=here/'logs'
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(p,data):
 with p.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
def sha(x):return hashlib.sha256(x).hexdigest()
def gray(path,s):
 assert sha(path.read_bytes())==s
 return Image.open(path).convert('L')
def run():
 start=time.time()
 cache.mkdir(exist_ok=True);logs.mkdir(exist_ok=True)
 roster=read(O/'15_Boundaries/Training/logs/train.csv')+read(O/'13_Hard_Negatives/Training/cache/dev.csv')
 assert len(roster)==len({r['id'] for r in roster})==len({r['sha'] for r in roster})==507
 archive=ZipFile(Path.home()/'Downloads/Rice_handoff.zip')
 from data import ds
 data=ds()
 paired=read(O/'04_Models/encoder/training.csv')+[r for r in data.rows if r['role']=='dev']
 byid={r['id']:r for r in paired}
 partial={r['id']:r for r in read(O/'10_Round2/approved.csv')}
 healthy={r['id']:r for r in read(O/'15_Boundaries/Training/logs/healthy.csv')}
 old={r['id'] for r in read(O/'09_Reviewed/approved.csv')}
 assert len(old)==76 and len(healthy)==218 and len(partial)==95
 assert {r['id'] for r in roster}==set(byid)|set(partial)|set(healthy)
 def tensor(g,n):
  folder=O/('15_Boundaries/Training/cache' if g=='extra' else '13_Hard_Negatives/Training/cache')
  return np.load(folder/(g+n+'.npy'),mmap_mode='r')
 sets={k:(tensor(k,'0'),tensor(k,'_teacher')) for k in ['train','extra','dev']}
 rows=[];thumb=[]
 for i,item in enumerate(roster):
  uid=item['id'];kind=item['kind'];group=uid;clear=None;mask=None
  if uid in byid:
   r=byid[uid];raw=data.read(r['photo']);mask=Image.open(io.BytesIO(data.read(r['mask']))).convert('L');group=r['group'];source=r['source']
  elif uid in partial:
   r=partial[uid];raw=(O/r['photo']).read_bytes();source=r['source']
   mask=gray(O/r['mask'],r['mask_sha256']);clear=gray(O/r['clear'],r['clear_sha256'])
   if uid in ['Hasan0074','Hasan0078']:group='Hasan0074'
  else:
   r=healthy[uid];raw=(O/r['photo']).read_bytes();source=r['source']
  assert sha(raw)==item['sha']
  with Image.open(io.BytesIO(raw)) as orig:
   orientation=orig.getexif().get(274,1)
   im=ImageOps.exif_transpose(orig).convert('RGB')
  if mask:
   assert orientation==1 and mask.size==im.size,(uid,orientation)
  w,h=im.size
  thumb.append(np.asarray(im.convert('L').resize((48,48),Image.Resampling.BILINEAR),dtype=np.float32))
  dims=(round(w*1024/max(im.size)),round(h*1024/max(im.size)))
  rgb=np.asarray(im.resize(dims,Image.Resampling.BICUBIC))
  def target(m,sz):return np.asarray(m.resize(sz,Image.Resampling.NEAREST))>127 if m else np.zeros(sz[::-1],bool)
  y=target(mask,dims);neg=target(clear,dims)
  y512=target(mask,(512,512))
  if mask:assert y.any() and y512.any() and not (neg&y).any()
  groupcache,j=('train',i) if i<391 else ('extra',i-391) if i<477 else ('dev',i-477)
  x0,a=sets[groupcache]
  pooled=x0[j].reshape(3,2,2,128,128).transpose(3,1,4,2,0).reshape(256,256,3)
  recovered=np.rint((pooled*[.229,.224,.225]+[.485,.456,.406])*1020)
  rgb512=np.asarray(im.resize((512,512),Image.Resampling.BICUBIC))
  assert np.array_equal(rgb512.reshape(256,2,256,2,3).sum((1,3)),recovered),(uid,orientation)
  np.savez(cache/f'{i:03d}.npz',rgb=rgb,mark=y,clear=neg,target=y512,teacher=a[j])
  labels,n=label(y512,np.ones((3,3)));area=np.bincount(labels.ravel())[1:]
  rows.append(dict(index=i,id=uid,source=source,kind=kind,sha=item['sha'],group=group,weight=item.get('weight',1.),role='dev' if i>=477 else 'fit',
       original_dev=int(i>=477),seen_in_A_fit=int(i<164 or uid in old),width=w,height=h,orientation=orientation,components=n,small=int((area<512).sum()),tiny=int((area<=64).sum())))
  if i%100==0:print(i,round(time.time()-start,1),flush=True)
 x=np.stack(thumb);x-=x.mean((1,2),keepdims=True);x/=np.maximum(1e-6,np.linalg.norm(x,axis=(1,2),keepdims=True))
 z=x.reshape(len(x),-1);near=np.zeros((len(z),len(z)),np.float32)
 for k in range(4):
  q=np.rot90(x,k,axes=(1,2))
  for v in [q,q[:,::-1]]:np.maximum(near,z@v.reshape(len(z),-1).T,out=near)
 groups=[r['group'] for r in rows]
 _,gid=connected_components((near>=.99)|np.equal.outer(groups,groups),directed=False)
 chosen={r['id'] for r in rows if r['original_dev']}|{'PS26','PS41'}
 rng=random.Random(1703)
 for source,k in [('Islam',30),('AACS',6)]:
  pool=sorted(r['id'] for r in rows if r['kind']=='Healthy' and r['source']==source)
  chosen.update(rng.sample(pool,k))
 held={gid[j] for j,r in enumerate(rows) if r['id'] in chosen}
 for j,r in enumerate(rows):
  r['fold_group']=int(gid[j]);r['role']='dev' if gid[j] in held else 'fit'
 assert not {r['fold_group'] for r in rows if r['role']=='fit'} & held
 save(logs/'roster.csv',rows);save(logs/'dev.csv',[r for r in rows if r['role']=='dev'])
 print('ready',len(rows),sum(r['role']=='fit' for r in rows),round(time.time()-start,1),flush=True)
if __name__=='__main__':run()
