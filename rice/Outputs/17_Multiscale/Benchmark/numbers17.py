"""Tabulate identity gains, retention, morphology and native versus legacy photo decisions."""
from pathlib import Path
from collections import Counter
import csv,json,hashlib,sys
here=Path(__file__).resolve().parent
root=here.parent
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(k):return read(here/(k+'.csv'))
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(k,rr):
 with (here/(k+'.csv')).open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def dump(p,d):p.write_text(json.dumps(d,indent=2),encoding='utf8')
A='A_filtered';C='combined'
def evaluate(complete):
 current=load(here/'benchmark_done.json')
 assert current['locks'][str(Path('Benchmark')/'protocol.md')]==sha(here/'protocol.md')
 rr=get('targets');m=get('metrics')
 names=list(dict.fromkeys(q['model'] for q in m))
 assert len(names)==10
 by_metric={(q['model'],int(q['grid'])):q for q in m}
 aggregate={k:{'model':k} for k in names}
 summary=[];identity=[];classes=[];by_source=[];paired=[]
 mask_inputs={q['id']:q for q in get('inputs') if q['group']=='benchmark'}
 assert len(mask_inputs)==48
 for grid in (128,512):
  table={k:{(q['id'],q['region']):q for q in rr if q['model']==k and int(q['grid'])==grid} for k in names}
  targets=table[A]
  eligible={t for t in targets if mask_inputs[t[0]]['eligible']=='1'}
  small={t for t,q in targets.items() if int(q['small'])}
  tiny={t for t,q in targets.items() if int(q['tiny'])}
  scopes={'all':set(targets),'small':small,'tiny':tiny,'larger':set(targets)-small}
  assert (len(small),len(tiny))==((116,52) if grid==128 else (133,67))
  hit={k:{t for t,q in table[k].items() if int(q['matched'])} for k in names}
  union=hit[A]|hit[C]
  assert (len(union&small),len(union&tiny))==((35,3) if grid==128 else (28,2))
  for t,q in targets.items():
   row=dict(grid=grid,id=t[0],region=t[1],source=mask_inputs[t[0]]['source'],eligible=int(t in eligible),tiny=q['tiny'],small=q['small'],area=q['area'],union=int(t in union))
   for k in names:row[k]=int(t in hit[k])
   identity.append(row)
  for k in names:
   assert table[k].keys()==targets.keys()
   metric=by_metric[k,grid]
   for size,subset in scopes.items():
    h=hit[k]&subset
    if size!='larger':assert len(h)==int(metric['matched' if size=='all' else size])
    scores=dict(model=k,grid=grid,band=size,n=len(subset),hits=len(h),overlap=sum(int(table[k][t]['covered'])>0 for t in subset))
    for tag,control in zip(['A','C','union'],[hit[A],hit[C],union]):
     before=control&subset
     scores[tag+'_lost']=len(before-h)
     scores[tag+'_gained']=len(h-before)
     if size in ('small','tiny'):
      aggregate[k][f'{size}{grid}_{tag}_lost']=len(before-h)
      aggregate[k][f'{size}{grid}_{tag}_gained']=len(h-before)
    summary.append(scores)
   for field in ('small','tiny','matched','unmatched','splits','merges','one','holes','new_merges'):
    aggregate[k][f'{field}{grid}']=int(metric[field])
   for field in ('pooled_iou','edge_f1','edge_precision','edge_recall','exact_f1','brown'):
    aggregate[k][f'{field}{grid}']=float(metric[field])
   for src in sorted(set(q['source'] for q in mask_inputs.values()))+['eligible','ineligible']:
    def keep(t):
     if src=='eligible':return t in eligible
     if src=='ineligible':return t not in eligible
     return mask_inputs[t[0]]['source']==src
    sub={t for t in targets if keep(t)}
    if not sub:continue
    by_source.append(dict(model=k,grid=grid,source=src,photos=len(set(t[0] for t in sub)),regions=len(sub),hit=len(sub&hit[k]),small=len(sub&small),small_hit=len(sub&hit[k]&small),tiny=len(sub&tiny),tiny_hit=len(sub&hit[k]&tiny),union_small_lost=len((union-hit[k])&small&sub),new_small=len((hit[k]-union)&small&sub)))
   for t in set(targets):
    if (t in hit[A])==(t in hit[C])==(t in hit[k]):continue
    paired.append(dict(model=k,grid=grid,id=t[0],region=t[1],area=targets[t]['area'],small=targets[t]['small'],tiny=targets[t]['tiny'],A=int(t in hit[A]),C=int(t in hit[C]),current=int(t in hit[k]),A_iou=targets[t]['best_iou'],C_iou=table[C][t]['best_iou'],current_iou=table[k][t]['best_iou']))
  for k in names:print(k,grid,'small',len(hit[k]&small),'new',len((hit[k]-union)&small),'union lost',len((union-hit[k])&small),'tiny',len(hit[k]&tiny),'unmatched',by_metric[k,grid]['unmatched'],flush=True)
 save('identities',identity);save('region_changes',sorted(paired,key=lambda q:(q['model'],q['grid'],q['id'],int(q['region']))));save('by_source',by_source);save('retention',summary)
 pairs=get('merge_pairs');detail=[]
 for n in ('128','512'):
  p={k:{(q['id'],q['first'],q['second']) for q in pairs if q['model']==k and q['grid']==n and q['current']=='1'} for k in names}
  for k in names:
   aggregate[k]['new_vs_combined_pairs'+n]=len(p[k]-p[C])
   for item in sorted(p[k]|p[A]|p[C]):
    detail.append(dict(model=k,grid=n,id=item[0],first=item[1],second=item[2],A=int(item in p[A]),C=int(item in p[C]),current=int(item in p[k])))
 save('merge_comparison',detail)
 if not complete:return
 done=load(here/'screen_done.json')
 assert done['locks']==current['locks'] and done['weights']==current['weights']
 assert sha(here/'inputs.csv')==done['inputs']==current['inputs']
 photos=get('photos');assert len(photos)==894*len(names)
 controls=get('controls')
 diffs=[];flags=[]
 for lab in ('Healthy','Blast'):
  rows=[q for q in photos if q['label']==lab]
  ids={q['id'] for q in rows}
  assert len(ids)==(420 if lab=='Healthy' else 474)
  prior={k:{q['id'] for q in controls if q['label']==lab and q['model']==k and int(q['legacy'])} for k in (A,C)}
  native={k:{q['id'] for q in rows if q['model']==k and int(q['flag'])} for k in names}
  if lab=='Blast':
   assert native[A]==native[C] and len(native[A])==451
   assert prior[A]==prior[C] and len(prior[A])==452
  else:assert (len(native[A]),len(native[C]))==(114,111)
  high={q['id'] for q in rows if q['eligible']=='1'}
  for k in names:
   final=native[k]
   item=dict(model=k,label=lab,n=len(ids),flags=len(final),eligible=len(high),eligible_flags=len(final&high),eligible_unflagged=len(high-final),eligible_A_alerts=len(native[A]&high),eligible_combined_alerts=len(native[C]&high))
   for key,base in [('A',native[A]),('C',native[C]),('legacy_A',prior[A]),('legacy_C',prior[C])]:
    item[key+'_lost']=len(base-final);item[key+'_gained']=len(final-base)
   flags.append(item)
   for uid in sorted((native[A]^final)|(native[C]^final)|(prior[A]^final)|(prior[C]^final)):
    diffs.append(dict(model=k,label=lab,id=uid,eligible=int(uid in high),A=int(uid in native[A]),C=int(uid in native[C]),legacy_A=int(uid in prior[A]),legacy_C=int(uid in prior[C]),current=int(uid in final)))
   if lab=='Healthy':aggregate[k].update(healthy=len(final),resolved=len(native[C]-final),introduced=len(final-native[C]))
   else:aggregate[k].update(blast=len(final),blast_lost=len(native[A]-final),blast_gained=len(final-native[A]),legacy_lost=len(prior[A]-final),legacy_gained=len(final-prior[A]))
 save('screen',flags);save('photo_changes',diffs)
 for k,v in aggregate.items():
  objective=v['healthy']<111 and v['blast_lost']==0 and v['small128']>34 and v['small512']>26
  identities=all(v[f'{t}{n}_union_lost']==0 for t in ('small','tiny') for n in (128,512))
  safe=v['unmatched512']<=127 and v['splits512']<=16 and v['merges512']<=10 and v['one512']==0 and all(v[q]>=aggregate[C][q] for q in ('pooled_iou512','edge_f1512'))
  v.update(objective=int(objective),preserve_small_tiny=int(identities),structure=int(safe),strict=int(safe and identities and objective))
  print(k,v['healthy'],v['blast'],v['blast_lost'],v['small128'],v['small512'],v['strict'])
 save('comparison',list(aggregate.values()))
 joint=aggregate['joint']
 value=dict(model='M',mode='joint') if joint['strict'] else dict(model='A',mode='filtered')
 dump(root/'selected.json',value)
 dump(here/'decision.json',dict(primary='joint',chosen=value,sha=sha(root/'selected.json'),targets=[k for k,v in aggregate.items() if v['objective']],strict=[k for k,v in aggregate.items() if v['strict']],thresholds=sha(here/'protocol.md')))
if __name__=='__main__':evaluate('complete' in sys.argv)
