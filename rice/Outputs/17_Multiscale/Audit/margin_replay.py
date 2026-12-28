"""Replay each active margin condition on frozen A maps. No cutoff search."""
from pathlib import Path
import csv,json,sys
import numpy as np
from PIL import Image,ImageOps
from collections import Counter
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root/'Fusion'))
import margin
margin.candidate.torch.set_num_threads(1)
def read(p):
 with (root/p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
 with (here/name).open('w',newline='',encoding='utf-8') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def gates(x):
 return dict(forest=x['forest']<.46,largest=x['largest']<48,area=x['area']<=64,halo=x['margin']>=.50,bg=x['bg']>=.10,rim=x['rim']>=.08,leaf=x['leaf']>=.10,red=x['red']<=10,local=x['local']<.95)
def run():
 a,c=[np.load(root/f'Maps/{key}_screen.npy',mmap_mode='r') for key in ('A','context')]
 rows=read('../09_Reviewed/Benchmark/res512_screen.csv')
 assert [r['id'] for r in rows]==json.loads((root/'Maps/A_screen.json').read_text())['ids']
 shadow=read('Benchmark/alert_check.csv');assert len(rows)==len(shadow)==894
 checks=[];pre=[]
 for i,(r,q) in enumerate(zip(rows,shadow,strict=True)):
  assert q['id']==r['id']
  if q['C']=='0':continue
  p=margin.forest.project(a[i]);_,count=margin.forest.components(p)
  if count.max()>=64 or count.max()<8 or count.sum()>96 or p.max()>=.9998:
   assert not int(q['passed_to_new']);continue
  with Image.open(root/'../02_Sources/JournalData'/r['path']) as im:rgb=ImageOps.exif_transpose(im).convert('RGB')
  x=margin.evidence(rgb,a[i],c[i])
  assert int(q['passed_to_new'])==int(x is not None)
  if x is None:continue
  assert x['forest']==float(q['forest']) and x['margin']==float(q['margin'])
  rules=gates(x)
  bad=[k for k,v in rules.items() if not v]
  assert (not bad)==margin.reject(x)==bool(int(q['new_reject']))
  checks.append(dict(id=q['id'],label=q['label'],**x,fails=' '.join(bad),failed=len(bad),reject=int(not bad)))
 for r,s in zip(read('Fusion/margin_features.csv'),read('Fusion/margin_checks.csv'),strict=True):
  assert r['id']==s['id']
  x={k:float(v) for k,v in r.items() if k not in ('id','kind','role','source') and v!=''}
  gate=bool(r['forest']) and all(gates(x).values())
  assert int(gate)==int(s['margin']) and int(bool(int(r['base'])) and (int(r['prior_veto']) or gate))==int(s['final_veto'])
  if int(r['base']) and gate and not int(r['prior_veto']):pre.append((r['id'],r['kind'],r['role']))
 print('Added at fit/dev',pre)
 print(Counter((r['label'],r['failed']) for r in checks))
 save('margin_replay.csv',checks)
 groups=[]
 for k in ['Blast','Healthy']:
  rr=[r for r in checks if r['label']==k]
  stats=dict(label=k,A=sum(int(q['A']) for q in shadow if q['label']==k),combined=sum(int(q['C']) for q in shadow if q['label']==k),features=len(rr))
  for field in gates(rr[0]):
   stats[field]=sum(gates(r)[field] for r in rr)
   rr=[r for r in rr if gates(r)[field]]
  print(stats)
  groups.append(stats)
 save('margin_cumulative.csv',groups)
if __name__=='__main__':run()
