"""Photo-level second opinion. Freeze all settings before screen outcomes.
No filenames, collection labels, EXIF, location, prior score tables or review
status enter the image features. Grouping and eligibility only use the roster.
"""
from prepare import *
import time
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
import sklearn
def save(name,rows):
 with (H/name).open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]))
  w.writeheader();w.writerows(rows)

def features(image,labels,a,c):
 # Plane support at two resolutions. All inputs are pixels or fixed-network probabilities.
 rgb=image.astype('float32')
 r,g,b=rgb.transpose(2,0,1)
 light=(r+2*g+b)/4
 white=(np.minimum(np.minimum(r,g),b)>202)&(np.maximum(np.maximum(r,g),b)-np.minimum(np.minimum(r,g),b)<40)
 # White background distance is only one cue. Include a whole-scene check and directional edge continuity.
 distance=ndi.distance_transform_edt(~white).clip(0,50) if white.any() else np.full(white.shape,50.)
 warm=ndi.uniform_filter(r-g,3)
 greenness=ndi.uniform_filter(g-b,3)
 pigment=(warm>8)&(greenness>1)&(light<211)
 dark=(light<80)&(warm>-3)
 damp=ndi.uniform_filter(light,11)-light
 l=labels.repeat(4,0).repeat(4,1)
 cc=c.repeat(2,0).repeat(2,1)
 whole=[(a>p).sum() for p in (.5,.9,.98,.995,.999)]+[(c>p).sum() for p in (.2,.6,.9,.99)]
 whole.extend([a.max(),c.max(),(a*cc).max(),(pigment&(a>.25)).sum(),(dark&(a>.25)).sum(),labels.max(),(labels>0).sum()])
 feat=[]
 for i,st in enumerate(ndi.find_objects(l),1):
  if st is None:continue
  sy,sx=st
  view=np.s_[max(0,sy.start-24):sy.stop+24,max(0,sx.start-24):sx.stop+24]
  m=(l[view]==i)
  y,x=np.nonzero(m)
  height,width=sy.stop-sy.start,sx.stop-sx.start
  eig=np.linalg.eigvalsh(np.cov([x,y]))
  ring=ndi.maximum_filter(m,33,mode='constant') & ~ndi.maximum_filter(m,5,mode='constant')
  if not ring.any():ring=m
  d=distance[view]
  f=[m.sum(),max(height,width)/min(height,width),eig[0]/eig[1],m.sum()/(height*width),np.mean(white[view][ring]),np.mean(d[m]<=3),np.mean(d[m]<=10)]
  # Measure whether the pale margin continues on both sides vs a focal interior spot.
  for flip in (False,True):
   mm=m.T if flip else m
   bg=white[view].T if flip else white[view]
   yy,xx=np.where(mm)
   j=int(np.mean(xx));k=int(np.mean(yy))
   section=bg[max(k-6,0):k+7,:]
   f.extend([np.mean(section[:,max(0,j-12):j+1]),np.mean(section[:,j:j+13])])
  f[7:]=sorted(f[7:])
  for val in (a,cc,distance,warm,greenness,light,damp):
   q=val[view]; z=q[m];u=q[ring]
   f.extend([np.mean(z),np.max(z),np.min(z),np.std(z),np.mean(z)-np.mean(u),np.std(u)])
  for val in (white,pigment,dark,(cc>.5),(a>.98)):
   f.extend([val[view][m].mean(),val[view][ring].mean()])
  feat.append(f)
 v=np.asarray(feat)
 return np.array([*whole,*v.min(0),*v.max(0)],dtype=float)
def extract():
 if (H/'features.npz').exists():
  z=np.load(H/'features.npz');return z['ids'],z['features']
 z=np.load(H/'alerts.npz')
 ids,rgb,lm=z['ids'],z['rgb'],z['labelmap']
 lut={k:i for i,k in enumerate(json.loads((M/'A_screen.json').read_text())['ids'])}
 a,c=[np.load(M/(s+'_screen.npy'),mmap_mode='r') for s in ['A','context']]
 X=[]
 for i,k in enumerate(ids):
  j=lut[k];X.append(features(rgb[i],lm[i],a[j],c[j]))
  if i%100==0:print('extracted',i,flush=True)
 X=np.stack(X);assert np.isfinite(X).all()
 np.savez(H/'features.npz',ids=ids,features=X)
 return ids,X
def metadata():
 imports=read(O/'30_Review_Import/cases.csv')
 decisions={r['case_id']:r['action'] for r in imports if r['group']=='regions'}
 reviewed_blast={r['image_id'] for r in imports if r['group']=='blast'}
 votes=defaultdict(set)
 for r in read(D/'Decisions/regions.csv'):
  k=r['region_id']
  if k not in decisions:assert r['decision']=='approve_fp'
  votes[r['image_id']].add(decisions.get(k,'negative'))
 assert len(votes)==108
 split={r['id']:r for r in read(D/'Split/eval.csv') if r['group']=='screen'}
 assert len(split)==894
 for k,r in split.items():
  if r['label']=='Blast':status='blast'
  elif not int(r['flag']):status='quiet'
  elif 'positive' in votes[k]:status='possible'
  elif 'ignore' in votes[k]:status='unresolved'
  else:status='negative'
  r.update(status=status,review=int(k in reviewed_blast))
  # Block consecutive blast image numbers together to reduce capture-sequence correlation.
  group='seq'+str((int(k[5:])-1)//12) if status=='blast' else r['group_id']
  fold=int(hashlib.sha256(('Leafy32:'+group).encode()).hexdigest(),16)%5
  r['fold']=fold
  r['fit']=int(r['flag']=='1' and r['role']!='audit' and status!='unresolved' and k not in reviewed_blast and 'ignore' not in votes[k])
 return split
def model(X,y,b,seed):
 # Conservative consensus. Lower scores mean less affirmative evidence.
 trees=ExtraTreesClassifier(n_estimators=240,min_samples_leaf=2,max_features='sqrt',class_weight='balanced',random_state=seed,n_jobs=1)
 lin=make_pipeline(StandardScaler(),LogisticRegression(C=.03,class_weight='balanced',max_iter=500))
 return np.column_stack([clf.fit(X,y).predict_proba(b)[:,1] for clf in (trees,lin)])
def experiment():
 data=metadata()
 ids,X=extract()
 assert set(ids)=={k for k,r in data.items() if r['flag']=='1'}
 y=np.array([data[k]['status']!='negative' for k in ids],int)
 fit=np.array([data[k]['fit'] for k in ids],bool)
 fold=np.array([data[k]['fold'] for k in ids])
 assert set(fold)==set(range(5))
 probe=np.zeros((len(ids),2));limits=np.zeros(len(ids));logs=[]
 for f in range(5):
  test=fold==f;train=(~test)&fit
  # Within each training split, get an out-of-fold floor for supported positives.
  p=[]
  for inner in set(fold[train]):
   sel=train&(fold!=inner);cal=train&(fold==inner)&(y==1)
   p.extend(model(X[sel],y[sel],X[cal],3200+int(inner)).max(1))
  limits[test]=min(.25,.8*min(p))
  probe[test]=model(X[train],y[train],X[test],3250+f)
  logs.append(dict(fold=f,train_negative=sum(train&(y==0)),train_positive=sum(train&(y==1)),test=sum(test),inner_min=min(p),cutoff=limits[test][0]))
 save('folds.csv',logs)
 for i,k in enumerate(ids):
  data[k].update(tree=probe[i,0],logistic=probe[i,1],score=probe[i].max(),threshold=limits[i])
 reports=[]
 for name,limit in [('calibrated',limits),('tight',.10),('conservative',.20),('moderate',.30),('open',.4),('diagnostic',.5)]:
  removed=set(ids[probe.max(1)<limit])
  for k,r in data.items():r[name]=int(r['flag']=='1' and k not in removed)
  def count(status):return sum(data[k]['status']==status for k in removed)
  reports.append(dict(rule=name,healthy=108-len(removed)+count('blast'),blast=451-count('blast'),lost_blast=count('blast'),removed_neg=count('negative'),removed_audit_neg=sum(data[k]['role']=='audit' and data[k]['status']=='negative' for k in removed),lost_possible=count('possible'),lost_unresolved=count('unresolved'),lost_review_blast=sum(data[k]['review'] for k in removed)))
 for r in data.values():
  for k in ['tree','logistic','score','threshold']:r.setdefault(k,'')
 save('scores.csv',list(data.values()));save('comparison.csv',reports)
 print(reports)
 print('sklearn',sklearn.__version__)
if __name__=='__main__':experiment()
