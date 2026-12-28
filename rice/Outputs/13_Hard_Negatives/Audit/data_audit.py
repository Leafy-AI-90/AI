import csv,json,hashlib,io,zipfile,sys
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from scipy.ndimage import label
here=Path(__file__).resolve().parent
out=here.parents[1];work=here.parent/'Training';cache=work/'cache'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return list(csv.DictReader(open(p,encoding='utf-8-sig')))
def save(p,rows):
 with (here/p).open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def load(n):return np.load(cache/(n+'.npy'),mmap_mode='r')
def proj(a):return (a[1::4,1::4]+a[1::4,2::4]+a[2::4,1::4]+a[2::4,2::4])*.25
def pool(a):return a.reshape(128,4,128,4).max((1,3)).astype(bool)
def setup():
 fit=read(out/'04_Models/encoder/training.csv')
 train=read(cache/'train.csv');dev=read(cache/'dev.csv')
 split=read(out.parent/'RicePilot/Training/split.csv')
 valid=read(out/'12_Augmentation/Healthy/validation_all_unique.csv')
 screen=set(r['id'] for r in read(out/'05_Benchmark/photo_screen_split.csv') if r['status']=='screen')
 indexed=read(out/'02_Sources/JournalData/images.csv')
 ss={r['sha256'] for r in indexed if r['id'] in screen}
 z=zipfile.ZipFile(Path.home()/'Downloads'/'Rice_handoff.zip')
 ext=list(csv.DictReader(io.StringIO(z.read('Rice_handoff/external/masks.csv').decode('utf-8-sig'))))
 sealed={r['image_sha256']for r in ext if r['split']=='test'}
 base=fit+[r for r in split if r['role']=='dev']
 src={r['id']:r for r in base}
 extra=read(out/'10_Round2/approved.csv')
 healthy=read(out/'12_Augmentation/Healthy/train.csv')
 assert [(r['id'],r['sha']) for r in train]==[(r['id'],r['sha'])for r in fit]+[(r['id'],r['image_sha256'])for r in extra]+[(r['id'],r['sha256'])for r in healthy]
 assert [(r['id'],r['sha']) for r in dev]==[(r['id'],r['sha']) for r in split if r['role']=='dev']
 protected={'dev':{r['sha']for r in dev},'segmentation':{r['sha']for r in split if r['role']in ('primary','external','challenge')},'quarantine':{r['sha']for r in split if r['role']=='hold'},'reserved':sealed,'screen':ss,'independent':{r['sha256']for r in valid}}
 assert list(map(len,protected.values()))==[30,48,10,22,894,86]
 assert len({r['sha']for r in train})==391
 assert not {r['sha']for r in train}&set.union(*protected.values())
 assert not {r['id']for r in train}&screen
 assert not {r['group'] for r in fit}&{r['group']for r in split if r['role']!='fit'}
 save('split_audit.csv',[dict(split=k,unique=len(v),train_matches=0)for k,v in protected.items()])
 src.update({r['id']:r for r in extra+healthy})
 def image(r):
  info=src[r['id']];p=info['photo']
  b=(out/p).read_bytes() if 'role' not in info else z.read('Rice_handoff/'+p)
  assert hashlib.sha256(b).hexdigest()==r['sha'] and r['sha'] not in sealed
  return Image.open(io.BytesIO(b)).convert('RGB')
 return train,dev,image
if __name__=='__main__':
 train,dev,image=setup();print('split checks OK',Counter(r['kind']for r in train))
 y,n=load('targets'),load('clear')
 assert not np.any(y&n) and not y[259:].any() and not n[259:].any()
 for i,r in enumerate(train):
  assert int(y[i].sum())==int(r['mark_pixels']) and int(n[i].sum())==int(r['clear_pixels'])
 assert (cache/'train_ready.json').exists()
 p=load('train_teacher');rows=[]
 for i,r in enumerate(train):
  q=proj(p[i]);a=q>=.90
  c,k=label(a,np.ones((3,3)));counts=np.bincount(c.ravel(),minlength=k+1)[1:]
  pos=pool(y[i]) if r['kind'] in ('Blast','approved') else a&False
  neg=pool(n[i]) if r['kind']=='approved' else np.ones_like(a) if r['kind'] in ('Healthy','Brownspot') else a&False
  rows.append(dict(id=r['id'],kind=r['kind'],pmax=float(q.max()),area=int(a.sum()),largest=int(counts.max(initial=0)),alert=int(np.any(counts>=8)),neg=int((a&neg&~pos).sum()),hit=int((a&pos).sum())))
 save('teacher_summary.csv',rows)
 for tag in ('Blast','approved','Healthy','Brownspot'):
  s=[r for r in rows if r['kind']==tag]
  print(tag,len(s),sum(r['area']>0 for r in s),sum(r['alert']for r in s),sum(r['neg'] for r in s),sum(r['pmax']>.5 for r in s))
