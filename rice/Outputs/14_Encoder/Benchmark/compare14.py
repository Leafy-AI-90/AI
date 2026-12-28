"""Combine frozen prior evidence and new paired scores. Only checks from the fixed core benchmark participate in selection."""
from qa14 import *
import re
def save(name,a):savecsv(here/(name+'.csv'),a)
def aggregate(tags):
 dirs=list(tags)
 def join(file):return [r for t in dirs for r in read(here/t/(file+'.csv'))]
 for t in tags:
  q=jsonfile(here/t/'verified.json')
  assert q['hash']==lock(t)[1] and q['policy_sha']==sha(policyfile(t))
  if t!='A':
   for group in ['screen','benchmark']:new_maps(t,group)
 fusion=prior/'Regional'
 history=read(prior/'comparison.csv')+read(fusion/'comparison.csv')
 rows=join('comparison')
 assert len(history)==103 and len(rows)==sum(len(names(t)) for t in tags)
 for m in ('raw','filtered'):
  oldrow=next(r for r in history if r['model']=='A_'+m)
  newrow=next(r for r in rows if r['model']=='A_'+m)
  assert all(oldrow[k]==newrow[k] for k in oldrow if k!='passes')
 def label_rows(new,key):
  return [dict(v,**{key:v[key].replace('control_','decoder14_') if v[key].startswith('control_') else v[key]}) for v in new]
 table=[{key:r.get(key,'') for key in rows[0]} for r in history if r['model'] not in ('A_raw','A_filtered')]+label_rows(rows,'model')
 assert len(set(r['model'] for r in table))==len(table)
 save('comparison',table)
 def original(file,key):
  return [r for r in read(prior/file) if r[key] not in ('A_raw','A_filtered')]
 save('both_grids',original('both_grids.csv','model')+read(fusion/'scores.csv')+label_rows(join('scores'),'model'))
 save('fragments',original('fragments.csv','tag')+read(fusion/'fragments.csv')+label_rows(join('fragments'),'tag'))
 scr=join('screen');pairs=join('regions')
 save('photo_changes',[r for r in scr if int(r['change'])])
 save('lesion_changes',[r for r in pairs if int(r['change'])])
 annual=[]
 previous={r['id']:r for r in scr if r['model']=='A_filtered'}
 assert len(previous)==894
 for r in rows:
  name=r['model'];a=[v for v in scr if v['model']==name]
  assert len(a)==len({v['id'] for v in a})==894
  for label,metric in [('Blast','blast'),('Healthy','healthy')]:
   pos={v['id'] for v in a if v['label']==label and v['flag']=='1'}
   ref={v['id'] for v in previous.values() if v['label']==label and v['flag']=='1'}
   assert len(pos)==int(r[metric]) and len(ref-pos)==int(r[metric+'_lost']) and len(pos-ref)==int(r[metric+'_added'])
   n=474 if label=='Blast' else 420
   annual.append(dict(method=name,label=label,n=n,flagged=len(pos),frac=len(pos)/n))
  for n in ('128','512'):
   q=[v for v in pairs if v['model']==name and v['grid']==n]
   target=lambda v:(v['id'],v['region'])
   ref={target(v) for v in q if int(v['previous'])}
   hits={target(v) for v in q if int(v['matched'])}
   assert len(ref-hits)==int(r['lost'+n])
   assert sum(int(v['previous'])*int(v['tiny']) for v in q)==2
   assert len(hits)==int(r['small' if n=='128' else 'native_small'])
 fs=read(fusion/'screen.csv')
 for lab in ('Healthy','Blast'):
  pts=[v for v in fs if v['label']==lab];f=sum(int(v['flag']) for v in pts)
  annual.append(dict(method='Regional_embeddings',label=lab,n=len(pts),flagged=f,frac=f/len(pts)))
 save('screen',original('screen.csv','method')+label_rows(annual,'method'))
 for f in ('both_grids.csv','fragments.csv','screen.csv'):assert len(read(here/f))==2*len(table)
 save('current_scores',rows)
 for r in rows:
  assert int(r['strict_goal'])==int(int(r['healthy'])<115 and not int(r['blast_lost']) and not int(r['lost128']) and not int(r['lost512']) and int(r['small'])>27 and int(r['native_small'])>23)
  assert int(r['passes'])==int(bool(int(r['strict_goal'])) and int(r['native_unmatched'])<=136 and int(r['singletons'])==0)
 for r in rows:
  name=r['model']
  if name.endswith('_dual'):
   print('Primary view',r,flush=True)
  for grid,key in [('128','small'),('512','native_small')]:
   q=[v for v in pairs if v['model']==name and v['grid']==grid]
   lost=sum(int(v['change'])==-1 for v in q)
   gained=sum(int(v['change'])==1 for v in q)
   assert int(r[key])==(27 if grid=='128' else 23)-lost+gained
   assert sum(v['tiny']=='1' and v['change']=='-1' for v in q)<=lost
 save('small_reference_ids',[r for r in pairs if int(r['previous'])])
 save('blast_reference_ids',[r for r in scr if r['label']=='Blast' and int(r['previous'])])
 lookup={r['model']:r for r in rows}
 deltas=[]
 def compare(x,y,factor):
  if x not in lookup or y not in lookup:return
  a,b=lookup[x],lookup[y]
  row=dict(before=x,after=y,contrast=factor)
  for metric in ['healthy','blast','small','native_small','tiny','native_tiny','native_unmatched','singletons','iou','native_iou']:
   row[metric]=round(float(b[metric])-float(a[metric]),8)
  for label,key in [('Healthy','healthy'),('Blast','blast')]:
   def ids(m):return {v['id'] for v in scr if v['model']==m and v['label']==label and v['flag']=='1'}
   i,j=ids(x),ids(y);row[key+'_removed']=len(i-j);row[key+'_new']=len(j-i)
  deltas.append(row)
 for mode in names('FT'):
  compare('control_'+mode,'FT_'+mode,'encoder versus matched decoder')
 for tag in ['FT','control']:
  for mode in names(tag):compare('A_filtered',tag+'_'+mode,'versus deployed A_filtered')
  compare('A_raw',tag+'_raw','training versus A_raw')
  compare(tag+'_raw',tag+'_filtered','fixed filtering')
  compare(tag+'_recover',tag+'_dual','addition of veto')
  compare(tag+'_suppress',tag+'_dual','addition of isolated regions')
 for mode in names('FT'):
  compare('controlplus_'+mode,'FTplus_'+mode,'expanded encoder versus expanded decoder')
  for t in ('FT','control'):
   compare(t+'_'+mode,t+'plus_'+mode,'new source plus one epoch')
   compare('A_filtered',t+'plus_'+mode,'expanded versus deployed A_filtered')
 if deltas:save('contrasts',deltas)
 changes=[]
 for r in rows:
  name=r['model']
  for n in ('128','512'):
   v=[v for v in pairs if v['model']==name and v['grid']==n]
   for scope in ['small','tiny']:
    q=[j for j in v if scope=='small' or j['tiny']=='1']
    changes.append(dict(model=name,grid=n,scope=scope,total=len(q),previous=sum(int(j['previous']) for j in q),hits=sum(int(j['matched']) for j in q),lost=sum(j['change']=='-1' for j in q),added=sum(j['change']=='1' for j in q),changed_images=len({j['id'] for j in q if int(j['change'])})))
 save('target_counts',changes)
 return rows,history,deltas
def choose(rows):
 primary=next(v for v in rows if v['model']=='FT_dual')
 decision=dict(model='FT',mode='dual') if int(primary['passes']) else dict(model='A',mode='filtered')
 others=[v['model'] for v in rows if int(v['passes']) and v['model']!='FT_dual']
 print('Primary',primary,'secondary qualifiers',others,'decision',decision,flush=True)
 return decision,others
if __name__=='__main__':aggregate(sys.argv[1:] or arms)

