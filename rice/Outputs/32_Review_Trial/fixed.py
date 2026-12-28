"""Single fitted model. Excludes the 26 audit photos, unresolved images and every Rifat blast photo from fitting."""
from context_gate import *
def fit_extra():
 aux=H/'aux.npz'
 if not aux.exists():
  roster=[r for r in read(O/'17_Multiscale/Training/logs/roster.csv') if r['role']=='fit' and r['kind'] in ('Blast','approved')]
  x=[];groups=[];uids=[]
  with np.load(D/'Global/fit.npz') as z:
   assert z['ids'].tolist()==[r['id'] for r in roster]
   for r,rgb,c,m in zip(roster,z['rgb'],z['c'],z['mask'],strict=True):
    lm=proposals(m)
    if not lm.any():continue
    with np.load(O/f"17_Multiscale/Training/cache/{int(r['index']):03}.npz") as d:
     assert d['target'].any()
     a=d['teacher'].squeeze()
     assert a.shape==(512,512)
    x.append(features(rgb,lm,a,c));groups.append(int(r['fold_group'])%5);uids.append(r['id'])
  assert len(uids)==161
  np.savez(aux,ids=uids,features=np.stack(x),fold=groups)
 z=np.load(aux)
 return z['features'],z['fold'],z['ids']
def frozen_fit(x,y):
 tree=ExtraTreesClassifier(n_estimators=240,min_samples_leaf=2,max_features='sqrt',class_weight='balanced',random_state=3299,n_jobs=1).fit(x,y)
 line=make_pipeline(StandardScaler(),LogisticRegression(C=.03,class_weight='balanced',max_iter=500)).fit(x,y)
 def export(b):
  t=b.tree_
  return np.c_[t.children_left,t.children_right,t.feature,t.threshold,t.value[:,0,1]/t.value[:,0].sum(1)]
 np.savez_compressed(H/'fixed_weights.npz',mean=line[0].mean_,scale=line[0].scale_,coef=line[1].coef_[0],bias=line[1].intercept_,**{f't{i}':export(t) for i,t in enumerate(tree.estimators_)})
 return tree,line
def predict(x):
 with np.load(H/'fixed_weights.npz') as w:
  logit=(x-w['mean'])/w['scale']@w['coef']+w['bias']
  probs=[]
  for i in range(240):
   t=w[f't{i}'];ix=np.zeros(len(x),int)
   while True:
    a=np.where(t[ix,0]>=0)[0]
    if len(a)==0:break
    curr=t[ix[a]]
    right=(x[a,curr[:,2].astype(int)].astype('float32')>curr[:,3])
    ix[a]=curr[np.arange(len(a)),right.astype(int)].astype(int)
   probs.append(t[ix,4])
  return np.column_stack([np.mean(probs,axis=0),1/(1+np.exp(-logit))])
def fit():
 z,g,k=fit_extra()
 data=metadata()
 ids,X=extract()
 sel=np.array([data[u]['fit']==1 and data[u]['status']!='blast' for u in ids])
 orig=ids[sel]
 assert not (set(orig)&set(k))
 assert not set(data[u]['group_id'] for u in orig)&set(r['group_id'] for r in data.values() if r['role']=='audit')
 x=np.vstack([z,X[sel]])
 fold=np.r_[g,[data[u]['fold'] for u in orig]]
 y=np.r_[np.ones(len(z),int),[int(data[u]['status']=='possible') for u in orig]]
 assert len(y)==228 and y.sum()==192
 oof=np.zeros((len(y),2))
 for f in range(5):
  val=fold==f
  oof[val]=model(x[~val],y[~val],x[val],3290+f)
 trees,line=frozen_fit(x,y)
 threshold=min(.30,.85*float(oof.max(1)[y==1].min()))
 save('fit_folds.csv',[dict(id=u,fold=t,label=v,tree=a,linear=b) for u,t,v,(a,b) in zip(np.r_[k,orig],fold,y,oof,strict=True)])
 (H/'fixed_lock.json').write_text(json.dumps(dict(protected_cutoff=threshold,fit_positive=int(y.sum()),fit_negative=int((1-y).sum()),version=sklearn.__version__,files={p.name:sha(p) for p in [H/'fixed.py',H/'prepare.py',H/'context_gate.py',H/'fixed_weights.npz',H/'fit_folds.csv',H/'alerts.npz']}),indent=2))
 probs=predict(X)
 assert np.allclose(probs,np.c_[trees.predict_proba(X)[:,1],line.predict_proba(X)[:,1]],atol=1e-7)
 reports=[];detail=[]
 for name,limit in [('protected',threshold),('low',.1),('mid',.2),('high',.3),('max',.4),('diagnostic',.5)]:
  removed=set(ids[probs.max(1)<limit])
  def count(status):return sum(data[u]['status']==status for u in removed)
  reports.append(dict(rule=name,threshold=limit,healthy=108-len(removed)+count('blast'),blast=451-count('blast'),lost_blast=count('blast'),removed_neg=count('negative'),removed_audit_neg=sum(data[u]['role']=='audit' and data[u]['status']=='negative' for u in removed),lost_possible=count('possible'),lost_unresolved=count('unresolved')))
 for u,(p,q) in zip(ids,probs):
  detail.append(dict(id=u,status=data[u]['status'],audit=int(data[u]['role']=='audit'),trained=int(u in orig),tree=p,linear=q,score=max(p,q),removed=int(max(p,q)<threshold)))
 save('fixed_summary.csv',reports);save('fixed_scores.csv',detail);print(reports)
if __name__=='__main__':
 if '--aux' in sys.argv:print('external fit photos',len(fit_extra()[0]))
 else:fit()
