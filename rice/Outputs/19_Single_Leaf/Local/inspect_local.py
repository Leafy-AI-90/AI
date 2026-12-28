"""Screen original Islam photographs against protected and prior review groups."""
from pathlib import Path
import csv,sys
import numpy as np
from PIL import Image
from scipy.ndimage import label
here=Path(__file__).resolve().parent
root=here.parent
out=root.parent
sys.path.insert(0,str(out/'18_Healthy_Review/Audit'))
from reference import read,write,old,thumb,sha
from merge import similarities,difference
prior=out/'18_Healthy_Review'
def index():
 legacy=np.load(prior/'Audit/protected.npz')
 extra=read(prior/'Audit/checks.csv')
 protected={r['sha256'] for r in read(prior/'Audit/protected.csv')+extra+read(prior/'Journals/evidence/Munna_screen.csv')}
 assert len(extra)==575
 more=np.stack([thumb(prior/r['path']) for r in extra])
 names=list(legacy['names'])+[r['id'] for r in extra]
 vec=np.concatenate((legacy['vec'],more))
 return protected,names,vec
def explore():
 protected,names,vec=index()
 pool={r['sha256'] for r in read(prior/'Audit/archive_index.csv')}
 allrows=read(old/'cluster.csv')
 rows=[r for r in allrows if r['sha256'] in pool]
 train=[r for r in allrows if r['sha256'] not in pool]
 x=np.stack([thumb(out/r['photo']) for r in rows])
 scores=similarities(x,vec);ph=difference(x,vec)
 for j,r in enumerate(rows):
  assert r['sha256']==sha(out/r['photo']) and r['sha256'] not in protected
  rgb=np.asarray(Image.open(out/r['photo']).convert('RGB'),np.float32)
  red,g,b=rgb.transpose(2,0,1)
  y=(g>red)&(g>b+10)
  ids,_=label(y,np.ones((3,3)))
  sizes=np.bincount(ids.ravel())[1:]
  main=ids==(sizes.argmax()+1)
  coords=np.argwhere(main)
  z=coords-coords.mean(axis=0)
  vals,axes=np.linalg.eigh(z.T@z)
  w,h=np.ptp(z@axes,axis=0)
  gap=min(abs(int(r['stamp'])-int(p['stamp'])) for p in train)
  fields=dict(max_prior=round(float(scores[j].max()),6),prior_id=names[scores[j].argmax()],pdist=int(ph[j].min()),nearest_prior_time=gap,
        area=round(main.mean(),4),isolated=round(main.sum()/y.sum(),4),elongated=round(np.sqrt(vals[1]/max(1,vals[0])),1),length=round(float(h)),thick=round(main.sum()/h,1))
  r.update(fields)
 write(here/'local_pool.csv',rows)
 for i in sorted(rows,key=lambda r:-r['thick']):
  if i['isolated']<.9 or i['elongated']<4 or i['max_prior']>=.90 or i['pdist']<=5:continue
  print(i['id'],*[i[k] for k in ('area','thick','length','isolated','elongated','max_prior','nearest_prior_time')])
if __name__=='__main__':explore()
