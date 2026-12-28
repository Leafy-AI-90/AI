"""Score two separately locked modules without writing to primary evaluation files."""
from pathlib import Path
import sys,time,os,json,csv
here=Path(__file__).resolve().parent
benchmark=here.parent/'Benchmark'
sys.path.insert(0,str(benchmark))
import evaluate15 as e, release15 as r
from common15 import filtered,sha,read,savecsv,writejson,Image,ds,np,Counter
baseline=e.baseline
results=here/'Results'
names=[baseline,'spatial','suppress','combined']
def predict(im,a,c,new,side):
 from spatial import refine
 from veto import veto
 old=filtered(a,c,im,side)[0]
 old128=old if side==128 else filtered(a,c,im,128)[0]
 flag=veto(im,a,c,new=new,base=old128.copy())
 assert isinstance(flag,(bool,np.bool_))
 alt=refine(im,a,c,new=new,side=side,base=old.copy())
 assert alt.shape==old.shape==(side,side) and alt.dtype==old.dtype==bool
 return {baseline:old,'spatial':alt,'suppress':np.zeros_like(old) if flag else old,'combined':np.zeros_like(old) if flag else alt}
def record():
 return {k:sha(here/k) for k in ('../selected.json','../Benchmark/protocol.md','protocol.md','Spatial/spatial.py','Healthy/veto.py','compare.py','../Benchmark/current.csv','../Benchmark/metrics.csv','../Benchmark/selection_check.json')}
def verify():
 a=read(results/'metrics.csv')
 assert [q for q in a if q['model']==baseline]==[q for q in read(benchmark/'metrics.csv') if q['model']==baseline]
 d=ds();rr=[q for q in d.rows if q['role'] in ('primary','challenge','external')]
 images=[d.pair(q)[1] for q in rr];ids=[q['id'] for q in rr]
 records=read(results/'photos.csv');parts=read(results/'targets.csv')
 for k in names:
  rows=[q for q in records if q['model']==k]
  assert len(rows)==len(set(q['id'] for q in rows))==894
  for n in (128,512):
   metric=next(q for q in a if int(q['grid'])==n and q['model']==k)
   z=np.load(results/f'Masks/{k}_{n}.npz')
   assert list(z['ids'])==ids
   small=[q for q in parts if q['model']==k and int(q['grid'])==n and q['small']=='1']
   old={(q['id'],q['region']) for q in small if q['previous']=='1'}
   before={(q['id'],q['region']) for q in small if q['matched']=='1'}
   assert len(old)==(27 if n==128 else 23) and len(old-before)==int(metric['lost_small'])
   checks=Counter()
   for j,(p,truth) in enumerate(zip(z['pred'],images,strict=True)):
    if rr[j]['label']!='Blast':continue
    y=np.asarray(truth.resize((n,n),Image.Resampling.NEAREST))>127
    item,hits=r.original_metrics(y,p,n)
    for f in ('tp','fp','fn','matched','regions'):checks[f]+=int(item[f])
    for h in hits:assert int(h['matched'])==int((ids[j],str(h['region'])) in before)
   assert all(checks[f]==int(metric[f]) for f in checks)
  for label in ('Healthy','Blast'):
   rec=next(q for q in read(results/'screen.csv') if q['model']==k and q['label']==label)
   earlier={q['id'] for q in rows if q['label']==label and q['previous']=='1'}
   now={q['id'] for q in rows if q['label']==label and q['flag']=='1'}
   assert len(now)==int(rec['flagged']) and len(earlier-now)==int(rec['lost']) and len(now-earlier)==int(rec['added'])
def main():
 started=time.monotonic()
 sys.path[:0]=[str(here/'Healthy'),str(here/'Spatial')]
 lock=json.loads((here/'lock.json').read_text(encoding='utf-8-sig'))
 initial=record()
 for k,v in lock.items():assert sha(here/k)==v,k
 for mod in (e,r):
  mod.names=names
  mod.here=results
  mod.predict=predict
 (results/'Masks').mkdir(parents=True,exist_ok=True)
 def safe_save(path,rr):
  if rr:return savecsv(path,rr)
  path.write_text((benchmark/path.name).read_text(encoding='utf-8-sig').splitlines()[0]+'\n',encoding='utf8')
 e.savecsv=safe_save
 e.masks();e.metrics();e.screening()
 if not any(int(q['change']) for q in read(results/'photos.csv')):safe_save(results/'photo_changes.csv',[])
 verify()
 rows=[r.total(k) for k in names]
 savecsv(results/'current.csv',rows)
 assert initial==record()
 writejson(results/'selection_check.json',dict(exploratory=True,pre_external_sha=initial['../selected.json'],primary_unchanged=True,locks=lock,hashes=initial))
 r.external()
 assert initial==record()
 for k,v in lock.items():assert sha(here/k)==v,k
 writejson(results/'timing.json',dict(seconds=time.monotonic()-started))
 print('Follow-up complete, primary unchanged',flush=True)
if __name__=='__main__':main()
