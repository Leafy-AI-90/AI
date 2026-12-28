"""Opt-in independent rice segmentation experiments. No model selection or evaluation input."""
from pathlib import Path
from functools import lru_cache
import argparse,hashlib,json,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'Training'))
from live import load_arm,model,torch,Image,inp,forward,policy,alert,filtered,np,read_image

modes=('combined','suppress','spatial')
@lru_cache(maxsize=1)
def modules():
    lock=json.loads((HERE/'lock.json').read_text(encoding='utf-8-sig'))
    for name in ('Healthy/veto.py','Healthy/forest.npz','Healthy/manifest.json','Spatial/spatial.py','Spatial/manifest.json'):
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=lock[name]:
            raise ValueError('Independent lock mismatch: '+name)
    sys.path[:0]=[str(HERE/'Healthy'),str(HERE/'Spatial')]
    from veto import veto
    from spatial import refine
    return veto,refine

@lru_cache(maxsize=1)
def weights():
    return load_arm('A'),model('res256'),load_arm('B')

@torch.inference_mode()
def evidence(im):
    modules()
    return tuple(forward(e,h,inp(im,side)[None])[0,0].numpy() for (e,h,*_),side in zip(weights(),(512,256,512)))

def output(im,maps,mode,grid):
    if mode not in modes or grid not in (128,512):raise ValueError('Bad mode or grid')
    veto,refine=modules()
    a,c,new=maps
    old128=filtered(a,c,im,128)[0]
    reject=mode!='spatial' and bool(veto(im,a,c,new=new,base=old128.copy()))
    def mask(n):
        base=old128 if n==128 else filtered(a,c,im,n)[0]
        if reject:return np.zeros_like(base)
        if mode=='suppress':return base
        return refine(im,a,c,new=new,side=n,base=base.copy())
    legacy=mask(128)
    pred=legacy if grid==128 else mask(grid)
    return pred,dict(research=True,mode=mode,grid=grid,pixels=int(pred.sum()),vetoApplied=reject,
        baselineAlert=bool(alert(old128)),largestAt128=int(policy.regions(legacy)[1][1:].max(initial=0)),alert=bool(alert(legacy)))

def predict(im,mode,grid):
    return output(im,evidence(im),mode,grid)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('photo',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--mode',choices=modes,required=True)
    p.add_argument('--grid',type=int,choices=(128,512),default=512)
    p.add_argument('--decode',choices=('native','screen'),default='native')
    a=p.parse_args(argv)
    if a.output.suffix.lower()!='.png' or a.output.exists():p.error('Provide an unused output path ending in .png')
    im=read_image(a.photo,a.decode)
    pred,result=predict(im,a.mode,a.grid)
    with a.output.open('xb') as f:Image.fromarray(pred.astype('uint8')*255).save(f,format='PNG')
    result.update(decode=a.decode)
    print(json.dumps(result),flush=True)
    return result
if __name__=='__main__':main()
