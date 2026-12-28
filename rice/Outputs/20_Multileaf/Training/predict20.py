"""Opt-in local verifier. The historical default stays unchanged."""
from pathlib import Path
import sys,argparse,json
import verifier as net
sys.path.insert(0,str(net.here.parents[1]/'17_Multiscale/Blind/Benchmark'))
import live_extra as ref
@net.torch.inference_mode()
def predict(im,arm,grids):
 m,extra=ref.fixed()
 a,c,b=ref.old.evidence(im)
 joint=bool(ref.fusion.screen_flags(im,a,c,b,None)['joint'])
 earlier=extra.reason(im,a,c) if joint else ''
 active=bool(joint and not earlier)
 remove,guard,score=net.inspect(im,a,c,net.load(arm)) if active else (False,'inactive',None)
 reject=earlier or remove
 new=None if reject else ref.ms.predict(im,a,c,m)
 z=ref.fusion.tiled(im) if active and not remove and min(im.size)>=1024 else None
 results={}
 for grid in grids:
  mask=net.np.zeros((grid,grid),bool) if reject else ref.fusion.variants(im,a,c,b,new,side=grid,zoom=z)['joint']
  alert=active and not remove
  if grid==128:assert alert==bool(ref.old.alert(mask))
  results[grid]=mask,dict(arm=arm,grid=grid,pixels=int(mask.sum()),priorAlert=active,alert=alert,priorVeto=earlier or None,verification=guard,maxScore=score,veto=remove)
 return results
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('photo',type=Path);p.add_argument('output',type=Path)
 p.add_argument('--arm',choices=['control','multi'],required=True)
 p.add_argument('--grid',type=int,choices=[128,512],default=512)
 args=p.parse_args()
 if args.output.exists() or args.output.suffix.lower()!='.png':p.error('Expected new PNG path')
 mask,info=predict(ref.read_rgb(args.photo),args.arm,[args.grid])[args.grid]
 with args.output.open('xb') as f:ref.Image.fromarray(mask.astype('uint8')*255).save(f,format='PNG')
 print(json.dumps(info))

