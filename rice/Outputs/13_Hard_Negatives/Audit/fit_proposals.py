from data_audit import *
from verifier import features,score
from sklearn.ensemble import ExtraTreesClassifier
from scipy.ndimage import binary_dilation
import time
start=time.monotonic()
train,dev,image=setup()
def extract():
 records=[];allx=[]
 z=zipfile.ZipFile(Path.home()/'Downloads'/'Rice_handoff.zip')
 masks={r['id']:r['mask'] for r in read(out.parent/'RicePilot/Training/split.csv') if r['role']=='dev'}
 for split,rows in [('train',train),('dev',dev)]:
  pred=load(split+'_teacher');y=load('targets' if split=='train' else 'dev_y')
  for i,r in enumerate(rows):
   prob=proj(pred[i]);m=prob>=.90
   if m.sum()<8:continue
   ids,elig,X=features(image(r),m,prob)
   if not len(elig):continue
   ispos=r['kind'] in ('Blast','approved')
   if split=='dev':
    ref=Image.open(io.BytesIO(z.read('Rice_handoff/'+masks[r['id']]))).convert('L')
    ref=np.asarray(ref.resize((512,512),Image.Resampling.NEAREST))>127
    truth=pool(ref)|(np.squeeze(y[i])>.5)
   else:
    ref=y[i];truth=pool(ref)
   native,k=label(pred[i]>=.90,np.ones((3,3)))
   allowed=np.bincount(native[ref.astype(bool)],minlength=k+1)>0;allowed[0]=False
   protected=truth|pool(allowed[native])
   for c,x in zip(elig,X):
    if ispos and not np.any((ids==c)&protected):continue
    records.append(dict(split=split,id=r['id'],kind=r['kind'],fold=int(r['sha'][:8],16)%5,component=int(c),area=int((ids==c).sum()),target=int(ispos)))
    allx.append(x)
 save('proposals.csv',records);np.save('features.npy',np.stack(allx))
if not (here/'features.npy').exists():extract()
rows=read(here/'proposals.csv');X=np.load(here/'features.npy')
fold=np.array([int(r['fold']) if r['split']=='train' else 5 for r in rows])
Y=np.array([int(r['target'])for r in rows]);T=fold<5
print(Counter((r['split'],r['kind']) for r in rows),flush=True)
def fit(ix):
 model=ExtraTreesClassifier(n_estimators=96,max_depth=7,min_samples_leaf=2,class_weight='balanced',random_state=811,n_jobs=1,max_features=.45)
 model.fit(X[ix],Y[ix]);return model
cross=np.zeros(len(rows))
for k in range(5):
 ix=fold==k;cross[ix]=fit(T&~ix).predict_proba(X[ix])[:,1]
model=fit(T)
pred=model.predict_proba(X)[:,1];cross[~T]=pred[~T]
for k in (T,~T):
 for v in range(2):
  sel=k&(Y==v)
  if sel.any():print(v,sel.sum(),np.percentile(cross[sel],[0,5,25,50,95,100]),flush=True)
t=max(0.,min(.4,float(min(cross[Y==1].min(),pred[Y==1].min()))-.05))
trees=[]
for e in model.estimators_:
 q=e.tree_;tree=[]
 for k,j in enumerate(q.feature):
  if j<0:tree.append([-1,float(q.value[k,0,1]/q.value[k,0].sum())])
  else:tree.append([int(j),float(q.threshold[k]),int(q.children_left[k]),int(q.children_right[k])])
 trees.append(tree)
replay=np.array([score(x,trees)for x in X])
assert np.max(np.abs(replay-pred))<1e-6
for r,a,b in zip(rows,cross,replay):r.update(cross=a,final=b,drop=int(b<t))
save('scores.csv',rows)
print('chosen',t,'OOF',sum((cross<t)&T),'final',sum((pred<t)&T),'dev',sum((pred<t)&~T),'elapsed',time.monotonic()-start,flush=True)
(here/'frozen.json').write_text(json.dumps(dict(threshold=t,trees=trees),separators=(',',':')))
for f in ('verifier.py','frozen.json','Protocol.md'):print(f,sha(here/f))
