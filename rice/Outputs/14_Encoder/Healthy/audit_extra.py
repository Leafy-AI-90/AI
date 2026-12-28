from check import *
import repository as repo
from scipy.sparse.csgraph import connected_components
old=out/'12_Augmentation/Healthy'
cache=np.load(old/'ref.npz')
refs=set(cache['sha'])
refnames=list(cache['name']);v=cache['vec']
for f in ('validation_all_unique.csv','cluster.csv'):
 rr=read(old/f);refs.update(r['sha256']for r in rr)
 refnames.extend(r['id'] for r in rr)
 v=np.vstack((v,desc(np.stack([thumb((out/r['photo']).read_bytes())for r in rr]))))
rows=[];u=[]
for i,p in enumerate(sorted(repo.basedir.glob('*.jpg')),1):
 b=repo.fetch(repo.prefix+'images/'+p.name);im=Image.open(io.BytesIO(b))
 ex=im.getexif();clock=ex.get_ifd(0x8769).get(36867)or ex.get(306)or ''
 stamp=datetime.datetime.strptime(clock,'%Y:%m:%d %H:%M:%S').timestamp() if clock else 0
 rows.append(dict(id=f'AACS{i:03}',photo=(root/p).relative_to(out).as_posix(),sha256=sha(b),source='AACS',width=im.width,height=im.height,clock=clock,stamp=stamp,camera=ex.get(272,''),prior_hash=int(sha(b) in refs)))
 u.append(thumb(b))
x=np.stack(u);z=desc(x)
a=np.zeros((len(rows),len(rows)),np.float32);b=np.zeros((len(rows),len(v)),np.float32)
for arr in [x,x[:,:,::-1]]:
 for k in range(4):
  y=desc(np.rot90(arr,k,axes=(1,2)))
  np.maximum(a,y@z.T,out=a);np.maximum(b,y@v.T,out=b)
np.fill_diagonal(a,-1)
times=np.array([r['stamp'] for r in rows])
burst=(np.abs(times[None,:]-times[:,None])<=8)&(times[None,:]>0)
nc,ix=connected_components((a>=.90)|burst)
for i,r in enumerate(rows):
 r.update(ref_nearest=refnames[b[i].argmax()],ref_corr=float(b[i].max()),near_id=rows[a[i].argmax()]['id'],near_corr=float(a[i].max()),group=ix[i]+1)
print('groups',nc,'prior',sum(r['prior_hash']for r in rows),b.max(),'camera',collections.Counter(r['camera'] for r in rows),'distinct',len(set(r['sha256']for r in rows)))
write('extra_pool.csv',rows)
np.save('extra_similarity.npy',a)
grid(rows,'extra_review',158,9,8)
