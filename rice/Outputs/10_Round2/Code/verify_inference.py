from infer import *
from policy import project
from PIL import Image
d=ds();rows=[r for r in d.rows if r['role'] in ('primary','external','challenge')]
for tag in ['verified','guard','old_filter','clean','update']:
 err=[]
 for size in [128,512]:
  stored=np.load(ROOT/'Benchmark'/(tag+'_'+str(size)+'.npz'))
  i=next(j for j,r in enumerate(rows) if r['id']=='PS81')
  im=d.pair(rows[i])[0]
  actual=predict(tag,im,size);expected=stored['pred'][i];err.append(int((actual!=expected).sum()))
  assert actual.any()
 print(tag,err,flush=True)
 assert sum(err)==0

