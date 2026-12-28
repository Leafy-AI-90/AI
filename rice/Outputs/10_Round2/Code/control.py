from score import *
from scipy.ndimage import label
from PIL import Image
def control():
 rows=[]
 for group in ['benchmark','screen']:
  ids,maps=maps_for(group)
  for n in ([128,512] if group=='benchmark' else [128]):
   baseline=[];new=[];flags=[]
   for i,uid in enumerate(ids):
    u,o,c=[p[i] for p in maps]
    a=masks(o,o,c,n,['guard'])['guard']
    b=masks(u,o,c,n,['guard'])['guard']
    if group=='benchmark':baseline.append(a);new.append(b)
    aa=int(regions(a)[1][1:].max(initial=0)>=8);bb=int(regions(b)[1][1:].max(initial=0)>=8)
    rows.append(dict(group=group,grid=n,id=uid,changed_pixels=int(np.count_nonzero(a!=b)),without_new=aa,with_new=bb))
   if group=='benchmark':
    z=np.load(B/f'guard_{n}.npz')
    assert np.array_equal(np.stack(new),z['pred'])
    print(n,'altered pixels',int(np.sum(np.stack(new)!=np.stack(baseline))))
   else:
    rr={r['id']:r for r in read(B/'per_screen.csv') if r['method']=='guard'}
    for cl in ('Healthy','Blast'):
     s=[r for r in rows if r['group']=='screen' and rr[r['id']]['label']==cl]
     assert all(r['with_new']==int(rr[r['id']]['flag']) for r in s)
     print(cl,len(s),sum(r['without_new'] for r in s),sum(r['with_new'] for r in s),sum(r['with_new']!=r['without_new'] for r in s))
 savecsv(B/'guard_control.csv',rows)
if __name__=='__main__':control()
