"""Retrospective grouped validation for the two-gate candidate, never an untouched evaluation."""
from fixed import *
sys.path.insert(0,str(O/'33_Pair_Trial/Spatial'))
import native as n
from collections import Counter
def groupfold(d,u):
 return d[u]['fold']
def fit_data():
 d=metadata()
 new={q['image_id'] for q in read(O/'30_Review_Import/cases.csv') if q['action']=='positive' and q['group']=='blast'}
 z,g,k=fit_extra();ids,X=extract()
 use=np.array([u in new or (d[u]['fit'] and d[u]['status']!='blast') for u in ids],bool)
 xx=np.vstack([z,X[use]])
 y=np.r_[np.ones(len(z),int),[int(d[u]['status']!='negative') for u in ids[use]]]
 f=np.r_[g,[groupfold(d,u) for u in ids[use]]]
 assert len(xx)==237 and len(new)==9
 return d,ids,X,xx,y,f
def gate(x,y,f,xt):
 seeds=(3401,3402,3403)
 estimates=[]
 for seed in seeds:
  o=np.zeros((len(y),2))
  for i in set(f):
   v=f==i
   o[v]=model(x[~v],y[~v],x[v],seed)
  estimates.append(o)
 floor=np.max(estimates,axis=(0,2))[y==1].min()
 test=np.max([model(x,y,xt,seed) for seed in seeds],axis=(0,2))
 return test,min(.30,.85*floor)
def crop_model(x,y,f,views,vf,yy):
 # In each outer fit, calibrate only from remaining groups.
 pred=np.full(len(views),np.nan)
 for i in set(f):
  sel=f!=i
  m=n.model().set_params(n_jobs=1).fit(x[sel],y[sel])
  pred[vf==i]=n.support(m,[v for v,k in zip(views,vf,strict=True) if k==i])
 assert np.isfinite(pred).all()
 m=n.model().set_params(n_jobs=1).fit(x,y)
 full=n.support(m,views)
 cut=.9*min(pred[yy==1].min(),full[yy==1].min())
 return m,cut
def spatial(m,u,lm):
 rgb=n.image(u); h,w=rgb.shape[:2]; q=n.upscale(lm,(h,w))
 rows=[]
 for k in range(1,int(lm.max())+1):
  ind=n.choose(np.flatnonzero(q==k))
  rows.append(n.samples(rgb,ind))
 return n.support(m,rows).max()
def main():
 d,ids,X,xx,y,f=fit_data()
 outer=np.array([groupfold(d,u) for u in ids])
 # The original function writes its ledger. Redirect it to equality-only verification.
 def check(path,ledger):
  assert [{a:str(b) for a,b in r.items()} for r in ledger]==read(path)
 n.write=check
 x,yy,gg,views,vr=n.train_data()
 assert len(yy)==26450
 folds=np.array([groupfold(d,u) for u in gg]);vf=np.array([groupfold(d,u['id']) for u in vr])
 vc=np.array([u['target'] for u in vr])
 with np.load(H/'alerts.npz') as z:
  assert np.array_equal(ids,z['ids'])
  lm=z['labelmap']
 final={};audit=[]
 for j in range(5):
  t=f!=j;val=np.where(outer==j)[0]
  pred,limit=gate(xx[t],y[t],f[t],X[val])
  train=folds!=j;v=vf!=j
  assert not set(gg[train])&{d[ids[i]]['group_id'] for i in val}
  m,sc=crop_model(x[train],yy[train],folds[train],[q for q,inc in zip(views,v) if inc],vf[v],vc[v])
  for i,p in zip(val,pred,strict=True):
   u=ids[i];q=spatial(m,u,lm[i]) if p<limit else None
   change=q is not None and q<sc
   final[u]=dict(photo_score=p,photo_cut=limit,pixel_score=q,pixel_cut=sc,after=int(not change))
  audit.append(dict(fold=j,train_photo=len(y[t]),train_pixels=len(yy[train]),test_alerts=len(val),photo_cut=limit,pixel_cut=sc))
  print(audit[-1],flush=True)
 assert len(final)==559
 rows=[]
 for u,r in d.items():
  out=final.get(u,dict(photo_score='',photo_cut='',pixel_score='',pixel_cut='',after=0))
  rows.append(dict(id=u,group=r['group_id'],fold=r['fold'],status=r['status'],role=r['role'],label=r['label'],review15=r['review'],before=int(r['flag']),**out))
 save('nested_photos.csv',rows);save('nested_folds.csv',audit)
 dif=[r for r in rows if r['before']!=r['after']]
 print(Counter(r['status'] for r in dif),[r['id'] for r in dif]);print('audit',[r['id'] for r in dif if r['role']=='audit'])
if __name__=='__main__':main()
