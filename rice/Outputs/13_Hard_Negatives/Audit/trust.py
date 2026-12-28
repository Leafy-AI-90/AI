from data_audit import *
T=load('train_teacher');Y=load('targets');train=read(cache/'train.csv');rows=[]
for i,r in enumerate(train):
 k=r['kind']
 if k not in ('Brownspot','Healthy'):continue
 trusted=Y[i].astype(bool) if k=='Brownspot' else np.ones_like(Y[i],bool)
 pos=T[i]>=.9
 rows.append(dict(id=r['id'],kind=k,eligible=trusted.sum(),active=(trusted&pos).sum(),outside=(pos&~trusted).sum(),k=max(1,int(round(trusted.sum()/100)))))
save('minable.csv',rows)
for k in ('Healthy','Brownspot'):
 s=[r for r in rows if r['kind']==k];print(k,sum(r['active']>0 for r in s),sum(r['active'] for r in s),sum(r['outside']for r in s),sum(r['k']for r in s))
if (cache/'balance.npy').exists():
 W=load('balance');positive=0;tiny=0;small=0
 for i,r in enumerate(train):
  if r['kind'] not in ('Blast','approved'):continue
  ids,n=label(Y[i],np.ones((3,3)))
  a=np.bincount(ids.ravel())[1:]
  assert np.allclose(np.bincount(ids.ravel(),weights=W[i].ravel()),np.r_[0.,np.ones(n)/n],atol=1e-6)
  positive+=n;tiny+=sum(a<=64);small+=sum(a<512)
 print('weights',positive,small,tiny)
