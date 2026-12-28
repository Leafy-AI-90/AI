"""Two deterministic group repartitions, no threshold search or outcome-based ranking.
Read only earlier inputs. Keep each repeat separate. Use a single worker thread."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
from nested import *
from threadpoolctl import threadpool_limits
import nested
from functools import lru_cache
import ctypes
def low_priority():
 h=ctypes.windll.kernel32.GetCurrentProcess()
 ctypes.windll.kernel32.SetPriorityClass(h,0x4000)
def key(g):
 return int(hashlib.sha256((salt+':'+str(g)).encode()).hexdigest(),16)%5
def fresh(d,u):
 g='seq'+str((int(u[5:])-1)//12) if d[u]['status']=='blast' else d[u]['group_id']
 return key(g)
@lru_cache(maxsize=1)
def arrays():
 return n.train_data_original()
def aux():
 z,_,k=fit_extra()
 fo={r['id']:r['fold_group'] for r in read(O/'17_Multiscale/Training/logs/roster.csv')}
 return z,np.array([key('aux'+fo[u]) for u in k]),k
def write(p,r):
 if p.endswith('photos.csv'):
  for row in r:row['fold']=fresh({row['id']:dict(row,group_id=row['group'])},row['id'])
 save(salt+'_'+p,r)
if __name__=='__main__':
 low_priority()
 n.train_data_original=n.train_data
 n.train_data=arrays
 nested.groupfold=fresh
 nested.fit_extra=aux
 nested.save=write
 with threadpool_limits(limits=1):
  for salt in ('Repeat2','Repeat3'):
   print(salt,flush=True)
   nested.main()
