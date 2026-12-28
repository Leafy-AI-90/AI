"""Combine frozen prior evidence and new paired scores. Only checks from the fixed core benchmark participate in selection."""
from qa13 import *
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
 fusion=prior.parent/'Training/fusion_results'
 history=read(prior/'comparison.csv')+read(prior.parent/'Training/fusion_summary.csv')
 rows=join('comparison')
 assert len(history)==81 and len(rows)==sum(len(names(t)) for t in tags)
 for m in ('raw','filtered'):
  oldrow=next(r for r in history if r['model']=='A_'+m)
  newrow=next(r for r in rows if r['model']=='A_'+m)
  assert oldrow==newrow
 table=[r for r in history if r['model'] not in ('A_raw','A_filtered')]+rows
 assert len(set(r['model'] for r in table))==len(table)
 save('comparison',table)
 def original(file,key):
  return [r for r in read(prior/file) if r[key] not in ('A_raw','A_filtered')]
 save('both_grids',original('both_grids.csv','model')+read(fusion/'scores.csv')+join('scores'))
 save('fragments',original('fragments.csv','tag')+read(fusion/'fragments.csv')+join('fragments'))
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
  annual.append(dict(method='E_fusion',label=lab,n=len(pts),flagged=f,frac=f/len(pts)))
 save('screen',original('screen.csv','method')+annual)
 for f in ('both_grids.csv','fragments.csv','screen.csv'):assert len(read(here/f))==2*len(table)
 save('current_scores',rows)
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
 for mode in names('HN'):
  compare('control_'+mode,'HN_'+mode,'mining versus matched control')
 for mode in names('HN'):
  compare('control8_'+mode,'HN8_'+mode,'mining versus control at epoch eight')
  for t in ('HN','control'):compare(t+'_'+mode,t+'8_'+mode,'final epoch versus development choice')
 for tag in ('HN','control','HN8','control8'):
  for mode in names(tag):compare('A_filtered',tag+'_'+mode,'replacement versus A_filtered')
  compare('A_raw',tag+'_raw','training versus A_raw')
  compare(tag+'_raw',tag+'_filtered','fixed filtering')
 compare('A_filtered','verifier_components','component verifier versus A_filtered')
 if deltas:save('contrasts',deltas)
 return rows,history,deltas
def choose(rows):
 primary=next(v for v in rows if v['model']=='HN_verify')
 decision=dict(model='HN',mode='verify') if int(primary['passes']) else dict(model='A',mode='filtered')
 secondary=[v['model'] for v in rows if int(v['passes']) and v['model']!='HN_verify']
 print('Primary',primary,'secondary qualifiers',secondary,'decision',decision,flush=True)
 return decision,secondary
if __name__=='__main__':
 scope();aggregate(sys.argv[1:] or arms)

