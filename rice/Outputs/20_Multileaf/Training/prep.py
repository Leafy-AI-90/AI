"""Local photo bags from earlier fit split and eligible Zenodo training additions."""
from verifier import *
import sys,csv,io,time
from PIL import ImageOps
O=here.parents[1]
old=O/'17_Multiscale/Training'
sys.path.insert(0,str(O/'17_Multiscale/Blind/Benchmark'))
import live_extra as ref
from scipy.ndimage import maximum_filter
torch.set_num_threads(3)
def read(path):
 with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(path,rows):
 with path.open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def prepare_bag(r,rgb,a,y=None):
 kind=r['kind'];positions=[]
 if kind=='Healthy':
  # Two strongest separated responses plus one real contrast edge.
  z=a.copy();gy,gx=np.gradient(rgb.mean(2));edge=maximum_filter(np.hypot(gy,gx),size=5)>=12
  for k in range(3):
   sel=np.where(edge,z,-1) if k==2 and (edge&(z>=0)).any() else z
   i,j=np.unravel_index(np.argmax(sel),z.shape)
   positions.append((int(i),int(j)))
   z[max(0,i-32):i+33,max(0,j-32):j+33]=-1
 else:
  ids,n=label(y,np.ones((3,3)))
  sizes=np.bincount(ids.ravel())[1:]
  order=np.argsort(sizes)
  for k in np.unique(np.r_[order[:8],order[-2:]])+1:
   yy,xx=np.nonzero(ids==k)
   for p in (np.argmax(a[yy,xx]),np.argmin((yy-yy.mean())**2+(xx-xx.mean())**2)):
    coord=(int(yy[p]),int(xx[p]))
    if coord not in positions:positions.append(coord)
 assert positions
 info=dict(id=r['id'],kind=r['kind'],role=r['role'],sha=r['sha'],peak=float(a.max()),points=json.dumps(positions),n=len(positions))
 return patches(rgb,positions),info
def legacy():
 from data import ds
 t=time.time();p=ds()
 paired={r['id']:r for r in read(O/'04_Models/encoder/training.csv')+[r for r in p.rows if r['role']=='dev']}
 others={r['id']:r for r in read(O/'10_Round2/approved.csv')+read(O/'15_Boundaries/Training/logs/healthy.csv')}
 rows=read(old/'logs/roster.csv')
 bags=[];info=[]
 for r in rows:
  uid=r['id']
  raw=p.read(paired[uid]['photo']) if uid in paired else (O/others[uid]['photo']).read_bytes()
  assert hashlib.sha256(raw).hexdigest()==r['sha']
  with Image.open(io.BytesIO(raw)) as src:rgb=frame(ImageOps.exif_transpose(src).convert('RGB'))
  with np.load(old/'cache'/f"{int(r['index']):03d}.npz") as f:
   x,i=prepare_bag(r,rgb,f['teacher'],f['target'])
  bags.append(x);info.append(i)
 np.save(here/'legacy.npy',np.concatenate(bags))
 save(here/'legacy.csv',info)
 print('legacy',len(info),sum(map(len,bags)),time.time()-t)
if __name__=='__main__':legacy()

