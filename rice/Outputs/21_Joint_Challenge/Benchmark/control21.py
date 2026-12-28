"""Native control audit. No writes to prior studies."""
from pathlib import Path
import os,sys,csv,json,hashlib,importlib.util,time,io
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
dest=Path(__file__).resolve().parent
home=dest.parent
out=home.parent
prev=out/'20_Multileaf/Benchmark'
sys.path.insert(0,str(prev))
import replay20 as ref
s=ref.s
from replay20 import read,savecsv,sha,jsonfile,writejson,np,torch
from PIL import Image,ImageOps
root=dest/'Masks'
root.mkdir(exist_ok=True)
primary='joint_veto'
arms=[primary,'Leaf','Tiny','Both']
def save(path,rows,cols=None):
 with path.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=cols or rows[0].keys());w.writeheader();w.writerows(rows)
def load_mask(arm,n):
 with np.load(root/f'{arm}_{n}.npz') as z:return list(z['ids']),z['pred']
def lock_inputs():
 m=jsonfile(prev/'replayed.json')
 assert m['controls']==sha(prev/'controls.csv') and m['veto']==sha(ref.study/'Blind/veto.py')
 assert m['old_default']==sha(ref.study/'selected.json')
 assert m['model_locks']==s.record()
 return dict(default=m['old_default'],inputs=sha(prev/'controls.csv'),protocol=sha(dest/'protocol.md'),old_replay=sha(prev/'replayed.json'),decoder=sha(ref.study/'Benchmark/native.py'))
def source(g):
 rr,load=s.data(g)
 ids,a,c,b,m=ref.probabilities(g)
 previous=[r for r in read(prev/'controls.csv') if r['group']==g]
 assert ids==[r['id'] for r in previous]==[r['id'] for r in rr]
 def get(j):
  im=load(rr[j]);assert s.digest(im)==previous[j]['rgb_sha']
  return im
 return ids,get,previous,a,c,b,m
def baseline():
 tic=time.monotonic();locks=lock_inputs()
 mod,_=s.runner()
 items=[]
 for group in ['benchmark','screen']:
  ids,get,old,a,c,b,m=source(group)
  if group=='benchmark':
   zp=s.old/'Augmentation/Maps/zoom_benchmark.npy';metadata=jsonfile(zp.with_suffix('.json'))
   assert sha(zp)==metadata['map_sha'] and ids==metadata['ids']
   zoom=np.load(zp,mmap_mode='r')
   predictions={128:[],512:[]}
  def one(j):
   uid=ids[j];im=get(j)
   joint=bool(mod.screen_flags(im,a[j],c[j],None,None)['joint'])
   remove=bool(joint and ref.gate(im,a[j],c[j]))
   keep=joint and not remove
   assert keep==bool(int(old[j][primary]))
   if group=='benchmark':
    for n in [128,512]:
     p=mod.variants(im,a[j],c[j],b[j],m[j],side=n,zoom=zoom[j] if min(im.size)>=1024 else None)['joint']
     if remove:p.fill(False)
     if n==128:assert s.flag(p)==keep
     predictions[n].append(p)
   return dict(id=uid,group=group,label=old[j]['label'],rgb_sha=old[j]['rgb_sha'],width=im.width,height=im.height,flag=int(keep))
  if group=='benchmark':
   for j in range(len(ids)):items.append(one(j))
   for n in [128,512]:
    stack=np.stack(predictions[n])
    for path in [prev/f'Masks/{primary}_{n}.npz',ref.blind/f'Masks/extra_veto_{n}.npz']:
     with np.load(path) as z:assert ids==list(z['ids']) and np.array_equal(stack,z['pred'])
    np.savez_compressed(root/f'{primary}_{n}.npz',ids=ids,pred=stack)
  else:
   with ThreadPoolExecutor(3) as pool:
    for j,q in enumerate(pool.map(one,range(len(ids)))):
     items.append(q)
     if j%200==0:print('screen',j,round(time.monotonic()-tic,2),flush=True)
 assert len(items)==942 and lock_inputs()==locks
 assert Counter(r['label'] for r in items if r['group']=='screen' and r['flag'])=={'Healthy':108,'Blast':451}
 savecsv(dest/'controls.csv',items)
 writejson(dest/'control.json',dict(**locks,seconds=time.monotonic()-tic,identities=sha(dest/'controls.csv')))
if __name__=='__main__':baseline()

