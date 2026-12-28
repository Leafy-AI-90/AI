"""Supplementary frame veto, with no overrides or new default selection."""
from pathlib import Path
import sys,importlib.util,time
dest=Path(__file__).resolve().parent
folder=dest.parent
study=folder.parent/'Benchmark'
sys.path.insert(0,str(study))
from map17 import *
from scipy.ndimage import label
from collections import Counter
def frozen():
 checks=jsonfile(dest/'lock.json')
 for src,h in checks.items():assert sha(folder/src)==h,src
 return {str(p.relative_to(root)):sha(p) for p in (root/'selected.json',study/'decision.json',study/'comparison.csv',study/'photos.csv',study/'benchmark_done.json',study/'screen_done.json',dest/'lock.json',dest/'protocol.md',dest/'score.py')}
def load_rule():
 spec=importlib.util.spec_from_file_location('additional_veto',folder/'veto.py')
 x=importlib.util.module_from_spec(spec)
 sys.modules[spec.name]=x;spec.loader.exec_module(x)
 return x
def reject(fn,im,a,c):
 v=fn.veto(im,a,c,None,None)
 assert isinstance(v,(bool,int,np.bool_,np.integer)) and v in (False,True)
 return int(v)
def score():
 tick=time.monotonic();hashes=frozen();fn=load_rule()
 oldrows=read(study/'photos.csv');oldphotos={(r['id'],r['model']):int(r['flag']) for r in oldrows}
 pairs=[];roster=read(study/'inputs.csv')
 benchmark_flags={}
 for group in ('benchmark','screen'):
  ids,a,c,b=openmaps(group)
  rr,load=data(group)
  assert ids==[r['id'] for r in rr]
  if group=='benchmark':
   with np.load(study/'Masks/joint_128.npz') as z:
    assert list(z['ids'])==ids
    initial={uid:int(policy.regions(p)[1][1:].max(initial=0)>=8) for uid,p in zip(ids,z['pred'])}
  else:initial={uid:oldphotos[uid,'joint'] for uid in ids}
  result=[]
  for j,row in enumerate(rr):
   uid=row['id'];prev=initial[uid]
   im=load(row) if prev else None
   veto=reject(fn,im,a[j],c[j]) if prev else 0
   reason=fn.reason(im,a[j],c[j]) if veto else ''
   if group=='screen':
    result.append(dict(id=uid,label=row['source_label'],A=oldphotos[uid,'A_filtered'],C=oldphotos[uid,'combined'],joint=prev,veto=veto,reason=reason,current=prev-veto))
   else:
    result.append(dict(id=uid,label=row['label'],joint=prev,veto=veto,reason=reason,current=prev-veto))
    benchmark_flags[uid]=veto
  savecsv(dest/(group+'_photos.csv'),result)
  if group=='screen':pairs=result
 summary=[]
 for lab in ('Healthy','Blast'):
  current=[q for q in pairs if q['label']==lab]
  flags={q['id'] for q in current if q['current']}
  for key in ('A','C','joint'):
   earlier={q['id'] for q in current if q[key]}
   summary.append(dict(label=lab,comparison=key,n=len(current),prior=len(earlier),after=len(flags),lost=len(earlier-flags),added=len(flags-earlier),lost_ids=' '.join(sorted(earlier-flags))))
 savecsv(dest/'summary.csv',summary)
 print(summary,flush=True)
 (dest/'Masks').mkdir(exist_ok=True)
 e.here=dest;e.names=['A_filtered','combined','joint','extra_veto'];e.baseline='A_filtered'
 for n in (128,512):
  for k in e.names:
   src='joint' if k=='extra_veto' else k
   with np.load(study/f'Masks/{src}_{n}.npz') as z:
    ids=list(z['ids']);pred=z['pred']
   if k=='extra_veto':
    for j,uid in enumerate(ids):
     if benchmark_flags[uid]:pred[j].fill(False)
   np.savez_compressed(dest/f'Masks/{k}_{n}.npz',ids=ids,pred=pred)
 e.metrics()
 for r in read(dest/'metrics.csv'):
  if r['model']=='extra_veto':continue
  controls=next(x for x in read(study/'metrics.csv') if x['model']==r['model'] and x['grid']==r['grid'])
  assert all(controls[k]==r[k] for k in ('small','tiny','matched','unmatched','edge_f1','pooled_iou'))
 target=read(dest/'targets.csv');paired=[]
 for n in ('128','512'):
  sets={k:{(q['id'],q['region']) for q in target if q['model']==k and q['grid']==n and q['matched']=='1'} for k in e.names}
  ref=[q for q in target if q['model']=='extra_veto' and q['grid']==n]
  for k in ('A_filtered','combined','joint','union'):
   hits=(sets['A_filtered']|sets['combined']) if k=='union' else sets[k]
   for band in ('all','small','tiny','larger'):
    sub={(q['id'],q['region']) for q in ref if band=='all' or (band=='larger' and q['small']=='0') or q.get(band)=='1'}
    y=sets['extra_veto']&sub
    paired.append(dict(grid=n,earlier=k,band=band,n=len(sub),prior=len(hits&sub),present=len(y),lost=len((hits&sub)-y),gained=len(y-hits)))
 savecsv(dest/'retention.csv',paired)
 assert frozen()==hashes
 writejson(dest/'checked.json',dict(files=hashes,seconds=time.monotonic()-tick))
@torch.inference_mode()
def external():
 before=frozen()
 ext=read(out/'12_Augmentation/Healthy/validation.csv')
 earlier={q['id']:int(q['flag']) for q in read(study/'external_photos.csv') if q['model']=='joint'}
 assert len(ext)==len(earlier)==23
 v=load_rule();net=prepare()
 results=[]
 for q in ext:
  uid=q['id'];prev=earlier[uid];x=0
  if prev:
   im=read_rgb(out/q['photo']);a,c,b=net([im]);x=reject(v,im,a[0],c[0])
  results.append(dict(id=uid,joint=prev,veto=x,current=prev-x))
 savecsv(dest/'external.csv',results)
 assert frozen()==before
 print('external',sum(q['current'] for q in results))
if __name__=='__main__':score();external()
