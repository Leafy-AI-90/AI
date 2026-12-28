"""Read existing predictions. No training, refitting, threshold search or new predictions."""
from pathlib import Path
import sys,csv,json,time,hashlib
from collections import Counter
here=Path(__file__).resolve().parent
study=here.parents[1]/'15_Boundaries'
bench=study/'Benchmark'
other=study/'Independent'/'Results'
sys.path.insert(0,str(bench))
from common15 import maps,read,ds,policy,Image,np,sha
from scipy.ndimage import label,distance_transform_edt
from scipy.optimize import linear_sum_assignment
conn=np.ones((3,3),bool)
models={'A_raw':bench,'A_filtered':bench,'combined':other}
kinds=['hit','raw_removed','weak','subthreshold','assignment','merge','split','undercovered','excess','boundary']
def write(name,records):
 with (here/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def safe(a,b):return a/b if b else 0
def identify(grid,y,p,raw,prob):
 g,count=label(y,conn);comp,num=label(p,conn)
 mat=np.bincount((g*(num+1)+comp).ravel(),minlength=(count+1)*(num+1)).reshape(count+1,num+1)
 area=mat.sum(1)[1:];sizes=mat.sum(0)[1:];overlap=mat[1:,1:]
 iou=overlap/np.maximum(area[:,None]+sizes[None,:]-overlap,1)
 u,v=linear_sum_assignment(iou,maximize=True);keep=iou[u,v]>=.5
 matched=dict(zip(u[keep],v[keep]))
 nearest=distance_transform_edt(~raw) if raw.any() else np.full(y.shape,np.inf)
 signal=prob[g>0]
 positions=np.where(g>0);index=g[positions]
 details=[]
 for i,length in enumerate(area):
  points=index==i+1
  rr=positions[0][points];cc=positions[1][points]
  peak=float(signal[points].max());near=float(nearest[rr,cc].min())
  raw_count=int(raw[rr,cc].sum())
  assert (peak>=np.float32(.90))==bool(raw_count)
  best=int(iou[i].argmax()) if num else -1
  active=np.flatnonzero(overlap[i]>0);n=len(active)
  covered=int(overlap[i].sum())
  joint=float(safe(covered,length+sizes[active].sum()-covered))
  intersection=int(overlap[i,best]) if n else 0
  estimate=int(sizes[best]) if n else 0
  best_iou=float(iou[i,best]) if n else 0.
  recall=intersection/length;precision=safe(intersection,estimate)
  touching=int((overlap[:,best]>0).sum()) if n else 0
  merged=int(any((overlap[:,j]>0).sum()>1 for j in active))
  if i in matched:why='hit'
  elif not n:
   if raw_count:why='raw_removed'
   elif peak<.5:why='weak'
   else:why='subthreshold'
  elif best_iou>=.50:why='assignment'
  elif touching>1:why='merge'
  elif n>1:why='split'
  elif recall<.5:why='undercovered'
  elif precision<.5:why='excess'
  else:why='boundary'
  s=(grid//128)**2
  size='tiny' if length<=4*s else 'small_other' if length<32*s else 'larger'
  details.append(dict(region=i+1,area=int(length),size=size,small=int(size!='larger'),why=why,matched=int(i in matched),intersects=int(n>0),covered=covered,missing=int(length-covered),fraction=float(covered/length),best_iou=best_iou,component=best+1 if n else 0,component_area=estimate,intersection=intersection,component_recall=float(recall),component_precision=float(precision),pieces=n,best_references=touching,any_merge=merged,union_iou=joint,raw_count=raw_count,peak_A=peak,mean_A=float(signal[points].mean()),distance_to_raw_px=near if np.isfinite(near) else '',near_raw=int(near<=grid//128),x=float(cc.mean()),y=float(rr.mean()),xmin=int(cc.min()),xmax=int(cc.max()),ymin=int(rr.min()),ymax=int(rr.max())))
 extras=[]
 for k,length in enumerate(sizes):
  n=int((overlap[:,k]>0).sum());target=int(overlap[:,k].argmax()) if n else -1
  why='matched' if k in matched.values() else 'no_overlap' if not n else 'multiple_targets' if n>1 else 'split_piece' if details[target]['pieces']>1 else 'one_target'
  extras.append(dict(component=k+1,area=int(length),unmarked=int(mat[0,k+1]),covered=int(overlap[:,k].sum()),touches=n,why=why))
 return details,extras
def summarize(rows):
 counts=Counter(r['why'] for r in rows)
 q=[r for r in rows if not r['matched']]
 no=[r for r in q if not r['intersects'] and not r['raw_count']]
 return dict(total=len(rows),**{k:counts[k] for k in kinds},miss=len(q),any_overlap=sum(r['intersects'] for r in rows),no_overlap=sum(1-r['intersects'] for r in rows),raw_absent=len(no),very_weak=sum(r['peak_A']<.10 for r in no),near_raw=sum(r['near_raw'] for r in no),split_misses=sum(r['pieces']>1 for r in q),union_reaches_half=sum(r['pieces']>1 and r['union_iou']>=.5 for r in q),merge_misses=sum(r['any_merge'] for r in q),below_half_coverage=sum(r['fraction']<.5 for r in q if r['intersects']),area=sum(r['area'] for r in rows),covered=sum(r['covered'] for r in rows),missing=sum(r['missing'] for r in rows),missing_on_hits=sum(r['missing'] for r in rows if r['matched']),near_match=sum(r['best_iou']>=.4 for r in q),photos=len(set(r['id'] for r in rows)))
def analyze():
 t=time.monotonic(); manifest={}
 ids,a,_,_=maps('benchmark')
 d=ds();items=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 assert [r['id'] for r in items]==ids
 images=[(r,d.pair(r)[1],i) for i,r in enumerate(items) if r['label']=='Blast'];assert len(images)==30
 records=[];components=[];summary=[];imagesum=[];extras=[];pixel_errors=[]
 for grid in [128,512]:
  for name,parent in models.items():
   path=parent/'Masks'/f'{name}_{grid}.npz'
   manifest[str(path.relative_to(study))]=sha(path)
   with np.load(path) as z:
    assert list(z['ids'])==ids
    masks=z['pred']
   if name=='A_raw':raw=masks
   expected={(r['id'],int(r['region'])):r for r in read(parent/'targets.csv') if int(r['grid'])==grid and r['model']==name}
   metrics=next(r for r in read(parent/'metrics.csv') if int(r['grid'])==grid and r['model']==name)
   header=dict(model=name,grid=grid)
   subset=[];parts=[]
   for r,truth,i in images:
    uid=r['id'];y=np.asarray(truth.resize((grid,grid),Image.Resampling.NEAREST))>127
    p=masks[i];prob=policy.project(a[i],grid);assert np.array_equal(raw[i],prob>=.90)
    info,prop=identify(grid,y,p,raw[i],prob)
    for v in info:
     old=expected[uid,v['region']]
     assert (v['area'],v['matched'],v['covered'],v['pieces'])==tuple(int(old[k]) for k in ('area','matched','covered','touches'))
     assert abs(v['best_iou']-float(old['best_iou']))<1e-10
    desc=dict(**header,id=uid,cohort=r['role'])
    here_rows=[dict(**desc,**v) for v in info]
    subset.extend(here_rows);parts.extend(dict(**desc,**v) for v in prop)
    imagesum.append(dict(**desc,**summarize(here_rows),extra=int((p&~y).sum()),unmatched=sum(v['why']!='matched' for v in prop)))
   assert len(subset)==len(expected)
   records.extend(subset);components.extend(parts)
   for size in ('all','tiny','small_other','small','larger'):
    block=[r for r in subset if size=='all' or size==r['size'] or (size=='small' and r['small'])]
    summary.append(dict(**header,size=size,**summarize(block)))
   for reason in kinds:
    block=[r for r in subset if r['why']==reason]
    pixel_errors.append(dict(**header,reason=reason,n=len(block),missing=sum(r['missing'] for r in block),covered=sum(r['covered'] for r in block)))
   for why in ('matched','no_overlap','multiple_targets','split_piece','one_target'):
    group=[r for r in parts if r['why']==why]
    extras.append(dict(**header,why=why,n=len(group),pixels=sum(r['area'] for r in group),outside=sum(r['unmarked'] for r in group),inside=sum(r['covered'] for r in group)))
   assert sum(r['unmarked'] for r in parts)==int(metrics['fp'])
   assert sum(r['covered'] for r in subset)==int(metrics['tp'])
   assert sum(r['missing'] for r in subset)==int(metrics['fn'])
   assert sum(r['why']!='matched' for r in parts)==int(metrics['unmatched'])
   print(name,grid,summary[-5],flush=True)
 changes=[]
 for grid in (128,512):
  maps_by_name={k:{(r['id'],r['region']):r for r in records if r['model']==k and r['grid']==grid} for k in models}
  for src,dst in (('A_raw','A_filtered'),('A_filtered','combined')):
   for key,r in maps_by_name[src].items():
    v=maps_by_name[dst][key]
    changes.append(dict(grid=grid,before=src,after=dst,id=key[0],region=key[1],size=r['size'],before_reason=r['why'],after_reason=v['why'],change=v['matched']-r['matched'],contact_change=v['intersects']-r['intersects'],coverage_change=v['covered']-r['covered'],iou_before=r['best_iou'],iou_after=v['best_iou']))
 for name,table in [('targets',records),('predictions',components),('overview',summary),('by_photo',imagesum),('outside',extras),('changes',changes),('pixel_errors',pixel_errors)]:write(name,table)
 (here/'checks.json').write_text(json.dumps(dict(masks=manifest,probability_sha=sha(study/'Maps/A_benchmark.npy'),verified_target_rows=len(records),seconds=time.monotonic()-t),indent=2),encoding='utf8')
if __name__=='__main__': analyze()
