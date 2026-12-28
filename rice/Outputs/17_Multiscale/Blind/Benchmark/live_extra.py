"""Explicit local research mode. No new default. Full oriented RGB only."""
from pathlib import Path
import sys,json,hashlib,importlib.util,argparse
from functools import lru_cache
here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path[:0]=[str(root/'Training'),str(root/'Benchmark'),str(root/'Fusion')]
from run_image import read_rgb,old,ms,Image
import fusion
import numpy as np

@lru_cache(maxsize=1)
def fixed():
 def verify(folder,items):
  for k,h in items.items():
   if hashlib.sha256((folder/k).read_bytes()).hexdigest()!=h:raise ValueError('Unverified file '+k)
 verify(here.parent,json.loads((here/'lock.json').read_text(encoding='utf-8-sig')))
 f=json.loads((root/'Fusion/frozen.json').read_text(encoding='utf-8-sig'))
 verify(root/'Fusion',f['sha256'])
 verify(root/'Training',{k:f['inputs'][k] for k in ('model.safetensors','locked.json','multiscale.py')})
 spec=importlib.util.spec_from_file_location('joint_veto_extra',here.parent/'veto.py')
 extra=importlib.util.module_from_spec(spec);spec.loader.exec_module(extra)
 return ms.load(),extra
@old.torch.inference_mode()
def live(im,grids=(512,)):
 net,module=fixed()
 a,c,b=old.evidence(im)
 active=bool(fusion.screen_flags(im,a,c,b,None)['joint'])
 reason=module.reason(im,a,c) if active else ''
 if active and bool(reason)!=bool(module.veto(im,a,c,None,None)):raise ValueError('Veto mismatch')
 new=None if reason else ms.predict(im,a,c,net)
 z=None if reason or not active or min(im.size)<1024 else fusion.tiled(im)
 output={}
 for grid in grids:
  if grid not in (128,512):raise ValueError('Output grid')
  mask=np.zeros((grid,grid),bool) if reason else fusion.variants(im,a,c,b,new,side=grid,zoom=z)['joint']
  flag=bool(active and not reason)
  if grid==128 and bool(old.alert(mask))!=flag:raise ValueError('Inconsistent alert')
  output[grid]=(mask,dict(mode='joint_veto',research=True,grid=grid,joint_alert=active,alert=flag,veto_reason=reason or None,pixels=int(mask.sum()),decode='native'))
 return output
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('photo',type=Path);p.add_argument('target',type=Path)
 p.add_argument('--mode',choices=['joint_veto'],required=True)
 p.add_argument('--grid',type=int,choices=(128,512),default=512)
 a=p.parse_args()
 if a.target.exists() or a.target.suffix.lower()!='.png':p.error('Specify an unused PNG path')
 mask,details=live(read_rgb(a.photo),(a.grid,))[a.grid]
 with a.target.open('xb') as f:Image.fromarray(mask.astype(np.uint8)*255).save(f,format='PNG')
 print(json.dumps(details))
if __name__=='__main__':main()
