"""Exploratory follow-up after original benchmark. Uses the nine approved blast images at photo level.
Unresolved cases never supply fitting targets. No training on the 26 audit photos."""
from fixed import *
from sklearn.ensemble import ExtraTreesClassifier
def follow():
 rows=read(H/'integrated_photos.csv')
 d=metadata()
 approved=[r for r in read(O/'30_Review_Import/cases.csv') if r['group']=='blast' and r['action']=='positive']
 accepted={r['image_id'] for r in approved}
 assert len(accepted)==9
 # Compute diagnostic interaction of the two already trained models that made different errors.
 for r in rows:r['joint_check']=int(r['updated']=='1' or r['photo']=='1')
 # Fit only on the original fit images and approved reviews. Out-of-fold calibration protects all positives.
 z,g,k=fit_extra();ids,X=extract()
 with np.load(H/'external.npz') as t:
  allx=np.vstack([X,t['features']]);allids=np.r_[ids,t['ids']]
 sel=np.array([(d[u]['fit'] and d[u]['status']!='blast') or u in accepted for u in ids],bool)
 xx=np.vstack([z,X[sel]]);uids=np.r_[k,ids[sel]]
 assert len(xx)==237 and all(d[u]['role']!='audit' for u in ids[sel])
 y=np.r_[np.ones(len(z),int),[int(d[u]['status']!='negative') for u in ids[sel]]]
 fold=np.r_[g,[d[u]['fold'] for u in ids[sel]]]
 out=[];test=[];log=[]
 for seed in (3401,3402,3403):
  oo=np.empty((len(xx),2))
  for f in range(5):
   val=fold==f
   oo[val]=model(xx[~val],y[~val],xx[val],seed)
  out.append(oo);test.append(model(xx,y,allx,seed))
  for i,u in enumerate(uids):log.append(dict(seed=seed,id=u,label=y[i],fold=fold[i],tree=oo[i,0],linear=oo[i,1]))
 save('followup_oof.csv',log)
 # Require unanimous low support for rejection at 85% of lowest OOF positive, upper bound 0.30.
 cal=np.max(out,axis=(0,2));floor=float(cal[y==1].min())
 limit=min(.30,.85*floor)
 pred=np.max(test,axis=(0,2))
 m=dict(zip(allids,pred))
 fit=set(uids)
 # Secondary conservative benchmark uses half the training positive floor.
 for r in rows:
  u=r['id'];p=m.get(u,1.)
  r.update(verified_fit=int(u in fit),follow_score=p,verified=int(int(r['base']) and p>=limit),half_floor=int(int(r['base']) and p>=limit/2),safe_pair=int(int(r['base']) and (p>=limit or r['updated']=='1')))
 save('followup_photos.csv',rows)
 summaries=[]
 for mode in ['joint_check','verified','half_floor','safe_pair']:
  lost=[r for r in rows if r[mode]!=int(r['base'])]
  def total(group,label):return sum(r[mode] for r in rows if r['group']==group and r['label']==label)
  summaries.append(dict(model=mode,healthy=total('screen','Healthy'),blast=total('screen','Blast'),lost_blast=sum(r['status']=='blast' for r in lost),lost_accepted_or_unsure=sum(r['status'] in ('unresolved','possible') for r in lost),removed_negative=sum(r['status']=='negative' for r in lost),audit_neg=sum(r['role']=='audit' and r['status']=='negative' for r in lost),mask_blast=total('benchmark','Blast'),brown=total('benchmark','Brownspot'),archive_blast=total('archive','Blast'),archive_healthy=total('archive','Healthy'),changes=' '.join(r['id'] for r in lost)))
 save('followup_summary.csv',summaries)
 (H/'followup.json').write_text(json.dumps(dict(exploratory=True,protected_fit=len(accepted),prior_fit=228,threshold=limit,floor=floor,lowest_positive=uids[y==1][cal[y==1].argmin()],fit_ids=sorted(fit),seeds=[3401,3402,3403]),indent=2))
 print(limit,summaries)
if __name__=='__main__':follow()
