"""Combine frozen prior evidence and new paired scores. Only checks from the fixed core benchmark participate in selection."""
from verify import *
import re
def save(name,a):savecsv(here/(name+'.csv'),a)
def aggregate(tags):
 dirs=list(tags)+(['E_de'] if tags==arms else [])
 def join(file):return [r for t in dirs for r in read(here/t/(file+'.csv'))]
 for t in tags:
  q=jsonfile(here/t/'verified.json')
  assert q['hash']==lock(t)[1] and q['policy_sha']==sha(here/'decision.py')
  if t!='A':
   for group in ['screen','benchmark']:new_maps(t,group)
 if tags==arms:
  assert (here/'E_de/verified.json').is_file()
  info=jsonfile(here/'E_de/verified.json')
  assert info['hash']==lock('E')[1] and info['policy_sha']==sha(here/'decision.py')
 rows=join('comparison');historical=read(old/'comparison.csv')
 assert len(historical)==43 and len(rows)==6*len(tags)+int(tags==arms)
 assert len(set(r['model'] for r in rows+historical))==len(rows+historical)
 table=[]
 for r in historical:
  table.append({k:(r[k] if i<13 else '') for i,k in enumerate(rows[0])})
 save('comparison',table+rows)
 save('both_grids',read(old/'both_grids.csv')+join('scores'))
 save('fragments',read(old/'fragments_all.csv')+join('fragments'))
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
 save('screen',read(old/'all_screen.csv')+annual)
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
 for mode in ['raw','filtered']:
  for x,y,factor in [('A','legacy','continuation under legacy transforms'),('A','B','continuation plus geometry'),('legacy','B','geometry versus legacy transform bundle'),('B','C','lighting'),('C','D','targeted zoom'),('D','E','healthy negatives')]:
   compare(x+'_'+mode,y+'_'+mode,factor)
 for t in tags:compare(t+'_raw',t+'_filtered','fixed filtering')
 save('contrasts',deltas)
 return rows,historical,deltas
def select(rows):
 passed=[r for r in rows if r['passes']=='1' and r['model']!='E_de']
 if not passed:passed=[r for r in rows if r['passes']=='1' and r['model']=='E_de']
 def ranking(r):
  t,m=r['model'].split('_')
  return int(r['healthy']),{'raw':1,'filtered':2}.get(m,3),['raw','filtered','both','rgb','context','either','de'].index(m),arms.index(t)
 pick=min(passed,key=ranking) if passed else next(r for r in rows if r['model']=='A_filtered')
 return pick,passed
def publish():
 trace=scope();assert trace['verified_training_arms']==arms
 rows,hist,deltas=aggregate(arms)
 pick,passed=select(rows);arm,mode=pick['model'].split('_')
 print('Selection',pick,'qualified',[r['model'] for r in passed],flush=True)
 trace=verify(arm,mode)
 from boundary import check
 path=here/(pick['model']+'_check.json')
 if '--force' in sys.argv or not path.exists() or jsonfile(path)['weights']!=lock(arm)[1] or jsonfile(path)['policy']!=sha(here/'decision.py'):check(arm,mode)
 assert jsonfile(path)['alert_changes']==0
 writejson(root/'selected.json',dict(model=arm,mode=mode))
 from report import report
 report(rows,hist,deltas,pick,passed,trace)
if __name__=='__main__':
 if len(sys.argv)>1 and '--force' not in sys.argv:print(select(aggregate(sys.argv[1:])[0])[0]['model'])
 else:publish()

