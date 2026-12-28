"""No refit. Cross-check 970 controls and independent fixed gates. The OOF diagnostic is separate."""
from fixed import *
from scipy.special import expit
P=O/'33_Pair_Trial'
def paired(x,labels):
 ret={}
 arms=['original','updated','paired']
 for arm in arms:
  active=[r for r in read(P/'validation.csv') if r['arm']==arm and r['selected']=='1']
  assert len(active)==3
  with np.load(P/'models.npz') as model:
   p=[]
   for r in active:
    mu,sd,w=model[f"{arm}_{r['seed']}_{r['epoch']}"]
    p.append(expit(np.clip((x-mu[:-1])/sd[:-1],-3,3)@w[:-1]+w[-1])-float(r['threshold']))
  ret[arm]={u:float(np.stack(p)[:,labels==u].max()) for u in set(labels)}
 return ret
def fusion():
 records=metadata()
 weights=json.loads((H/'fixed_lock.json').read_text())
 assert all(sha(H/p)==v for p,v in weights['files'].items())
 context={q['id']:float(q['score']) for q in read(H/'fixed_scores.csv')}
 p={arm:{r['id']:float(r['margin']) for r in read(P/'photos.csv') if r['arm']==arm and r['margin']} for arm in ('paired','original','updated')}
 with np.load(H/'external.npz') as z:
  context.update(zip(z['ids'],predict(z['features']).max(1)))
  extra=paired(z['regions'],z['region_id'])
  for arm in p:p[arm].update(extra[arm])
 controls=read(O/'20_Multileaf/Benchmark/controls.csv')+read(O/'20_Multileaf/Benchmark/held_controls.csv')
 active={r['id'] for r in controls if r['joint_veto']=='1'}
 assert len(controls)==970 and len(active)==608 and all(set(z)==active for z in [context,*p.values()])
 detail=[]
 fit_pair={r['id'] for r in read(P/'training.csv')}
 for r in controls:
  k=r['id']; base=int(r['joint_veto'])
  score=context.get(k,1.)
  pair=p['paired'].get(k,1.)
  old=p['original'].get(k,1.)
  new=p['updated'].get(k,1.)
  primary=score<weights['protected_cutoff']
  gates=dict(photo=primary,original=old<0,updated=new<0,paired=pair<0,
    # Principal combined rule requires agreement from both new verifiers.
    agree=primary and pair<0,
    strict=score<.10 and pair<0,consensus=score<.20 and pair<0,
    two_scale=score<.30 and pair<0,three_way=score<.30 and pair<0 and new<0,
    four_way=score<.4 and max(pair,old,new)<0)
  row=records.get(k,{})
  detail.append(dict(id=k,group=r['group'],label=r['label'],status=row.get('status','external'),role=row.get('role','external'),fit=int(k in fit_pair or row.get('fit',0) and row['status']!='blast'),review15=row.get('review',0),base=base,score=score,margin=pair,**{name:int(base and not clear) for name,clear in gates.items()}))
 save('integrated_photos.csv',detail)
 sums=[]
 for field in ['base',*gates]:
  changes=[r for r in detail if r['base']!=r[field]]
  def count(group,label):
   return sum(r[field] for r in detail if r['group']==group and r['label']==label)
  def removed(status):
   return sum(r['status']==status for r in changes)
  assert not any(r[field]>r['base'] for r in detail)
  sums.append(dict(rule=field,healthy=count('screen','Healthy'),blast=count('screen','Blast'),lost_blast=removed('blast'),lost15=sum(r['review15'] for r in changes),removed_negative=removed('negative'),removed_nonfit_negative=sum(r['status']=='negative' and r['fit']==0 for r in changes),removed_audit_negative=sum(r['status']=='negative' and r['role']=='audit' for r in changes),lost_possible=removed('possible'),lost_unsure=removed('unresolved'),mask_blast=count('benchmark','Blast'),brown=count('benchmark','Brownspot'),archive_healthy=count('archive','Healthy'),archive_blast=count('archive','Blast'),ids=' '.join(r['id'] for r in changes)))
 save('integrated.csv',sums);print('done',len(sums),flush=True)
if __name__=='__main__':fusion()
