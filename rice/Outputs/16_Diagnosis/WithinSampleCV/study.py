"""Exploratory within-sample verifier. No segmenter, mask ground truth or release files updated."""
from pathlib import Path
from collections import Counter
import csv,hashlib,time,json,re
import numpy as np
from scipy.ndimage import label,binary_dilation
from scipy.sparse.csgraph import connected_components
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier
here=Path(__file__).resolve().parent
root=here.parents[1]
screen=here.parent/'Screening'
maps=root/'15_Boundaries/Maps'
tta=here.parent/'Augmentation/Maps'
ones=np.ones((3,3),bool)
seed=1611
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(p,out):
 with (here/p).open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
def project(q):
 if len(q)==512:return (q[1::4,1::4]+q[1::4,2::4]+q[2::4,1::4]+q[2::4,2::4])*.25
 return (q[::2,::2]+q[::2,1::2]+q[1::2,::2]+q[1::2,1::2])*.25
def variables(m,p,c,im,f,t):
 ids,k=label(m,ones);area=np.bincount(ids.ravel())[1:]
 a=ids==1+area.argmax()
 yy,xx=np.where(a)
 length=max(np.ptp(xx),np.ptp(yy))+1
 rgb=np.array(im.resize((128,128),Image.Resampling.BICUBIC),dtype=np.float32)
 paper=(rgb.min(2)>=220)&(np.ptp(rgb,axis=2)<=24)
 neutral=(rgb.min(2)>=150)&(np.ptp(rgb,axis=2)<=30)
 rim=binary_dilation(neutral,ones,iterations=2)
 hood=binary_dilation(a,ones,iterations=2)
 ring=hood&~a
 ev=np.linalg.eigvalsh(np.cov(np.stack([xx,yy])))
 signal=rgb[:,:,0]-rgb[:,:,1]
 row=dict(size=int(a.sum()),total=int(m.sum()),nregions=int((area>=8).sum()),largest_share=a.sum()/m.sum(),density=a.sum()/length**2,
     elongation=float(np.sqrt((ev[1]+.25)/(ev[0]+.25))),local_peak=p[a].max(),mean_score=p[a].mean(),
     fringe=p[ring].mean(),context=c[hood].max(),mean_context=c[a].mean(),local_paper=paper[a].mean(),near_border=rim[a].mean(),
     bright_ring=paper[ring].mean(),local_red=signal[a].mean()-signal[ring].mean(),local_dim=rgb[ring,1].mean()-rgb[a,1].mean())
 adds=[]
 for q in (f,t):
  qm=q>=.90
  adds.append([q[a].max(),q[a].mean(),(qm&a).sum()/a.sum(),(qm&m).sum()/max((qm|m).sum(),1),np.abs(q[a]-p[a]).mean()])
 stats=['peak','mean','coverage','iou','variation']
 for j,name in enumerate(stats):
  row['aug_min_'+name]=min(v[j] for v in adds)
  row['aug_max_'+name]=max(v[j] for v in adds)
 return {k:float(v) for k,v in row.items()}
def prepare(rows):
 ids=[r['id'] for r in rows]
 def load(path):
  assert ids==json.loads(path.with_suffix('.json').read_text())['ids']
  return np.load(path,mmap_mode='r')
 a,c,f,t=[load(folder/(name+'_screen.npy')) for folder,name in [(maps,'A'),(maps,'context'),(tta,'flip'),(tta,'rot90')]]
 with np.load(screen/'masks128.npz') as z:
  assert ids==list(z['ids']);m=z['incumbent']
 thumb=[];shas=[];features=[];groups=[]
 for i,r in enumerate(rows):
  path=root/'02_Sources/JournalData'/r['path']
  shas.append(hashlib.sha256(path.read_bytes()).hexdigest())
  with Image.open(path) as data:
   data.draft('RGB',(480,480));im=data.convert('RGB')
  thumb.append(np.asarray(im.convert('L').resize((48,48),Image.Resampling.BILINEAR),dtype=np.float32))
  if int(r['A_alert']):
   z=variables(m[i],project(a[i]),project(c[i]),im,project(f[i]),project(t[i]))
   features.append(dict(id=r['id'],**z))
 save('features.csv',features)
 x=np.stack(thumb)
 x-=x.mean((1,2),keepdims=True)
 x/=np.maximum(1e-6,np.linalg.norm(x,axis=(1,2),keepdims=True))
 z=x.reshape(len(x),-1)
 near=np.zeros((len(x),len(x)),np.float32)
 for j in range(4):
  u=np.rot90(x,j,axes=(1,2))
  for v in [u,u[:,::-1]]:
   np.maximum(near,z@v.reshape(len(x),-1).T,out=near)
 similar=(near>=.99)|np.equal.outer(shas,shas)
 n,group=connected_components(similar,directed=False)
 np.fill_diagonal(near,-1)
 y=np.array([int(r['label']=='Blast') for r in rows])
 active=np.array([int(r['A_alert']) for r in rows],bool)
 rank=np.zeros(len(rows),int);fold=np.zeros_like(rank)
 for cls in (0,1):
  idx=sorted(np.flatnonzero(y==cls),key=lambda i:int(re.search(r'(\d+)$',ids[i])[1]))
  rank[idx]=np.arange(len(idx))
  for k,p in enumerate(np.array_split(idx,5)):fold[p]=k
 save('groups.csv',[dict(id=r['id'],label=r['label'],block=1+fold[i],rank=rank[i],group=group[i],nearest=ids[near[i].argmax()],correlation=near[i].max()) for i,r in enumerate(rows)])
 print('Similar groups',n,Counter(Counter(group).values()),flush=True)
 return y,active,group,fold,rank,features
def main():
 begin=time.monotonic()
 rows=read(screen/'screen.csv')
 assert len(rows)==894
 y,active,g,fold,rank,feats=prepare(rows)
 assert len(feats)==active.sum()==567
 def purge(pool,held):
  remove=np.isin(g,g[held])
  for c in [0,1]:
   ref=rank[held&(y==c)]
   if len(ref):remove|=(y==c)&np.isin(rank,[int(v)+j for v in ref for j in [-2,-1,0,1,2]])
  train=pool&~remove
  assert not set(g[train])&set(g[held])
  return train
 folds=[];details=[]
 for arm in ['static','augmented']:
  names=[k for k in feats[0] if k!='id' and (arm=='augmented' or not k.startswith('aug_'))]
  x=np.full((len(y),len(names)),np.nan)
  x[active]=[[r[k] for k in names] for r in feats]
  assert np.isfinite(x[active]).all()
  def predict(tr,te,s):
   rf=ExtraTreesClassifier(n_estimators=160,max_depth=6,min_samples_leaf=5,class_weight='balanced',random_state=s,n_jobs=1)
   rf.fit(x[tr],y[tr])
   return rf.predict_proba(x[te])[:,1]
  for k in range(5):
   held=fold==k
   test=held&active
   pool=purge(~held,held)
   train=pool&active
   inner=np.full(len(y),np.nan)
   for j in range(5):
    if j==k:continue
    inner_test=pool&(fold==j)
    tr=purge(pool&~inner_test,inner_test)&active
    inner[inner_test&active]=predict(tr,inner_test&active,seed+10*k+j)
   assert np.isfinite(inner[train]).all()
   floor=inner[train&(y==1)].min();threshold=min(.35,.90*floor)
   score=predict(train,test,seed+100+k)
   dropped=np.zeros(len(y),bool);dropped[test]=score<threshold
   rec=dict(arm=arm,fold=k+1,train_alerts=int(train.sum()),purged_alerts=int((~held&active&~train).sum()),train_positive_floor=floor,veto_threshold=threshold)
   for c,name in [(0,'healthy'),(1,'blast')]:
    rec[name+'_labels']=int(((y==c)&held).sum())
    rec[name+'_alerts']=int((test&(y==c)).sum())
    rec[name+'_vetoed']=int((dropped&(y==c)).sum())
   folds.append(rec)
   for i,q in zip(np.flatnonzero(test),score):
    details.append(dict(arm=arm,fold=k+1,id=rows[i]['id'],label=rows[i]['label'],positive_vote=q,cutoff=threshold,veto=int(dropped[i])))
  table=[r for r in details if r['arm']==arm]
  assert len(table)==len({r['id'] for r in table})==567
  print(arm,Counter(r['label'] for r in table if r['veto']),flush=True)
 save('folds.csv',folds);save('predictions.csv',details)
 print('seconds',round(time.monotonic()-begin,2),flush=True)
if __name__=='__main__':main()
