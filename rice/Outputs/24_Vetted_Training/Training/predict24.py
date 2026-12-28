"""Inference on a new image. No review metadata, annotations or cached test maps."""
import argparse,sys
from verifier import *
sys.path.insert(0,str(OUT/'21_Joint_Challenge/Benchmark'))
from control21 import s,ref
@torch.inference_mode()
def predict(im,n,conservative=False):
    params=load()
    if conservative:
        if sha(HERE/'fallback.md')!='a32944967142f26bbd1403001ffc2aef165126dc06d6ce144b83383613adcca0':
            raise RuntimeError('Fallback rule mismatch')
        params=(params[0],.10)
    fusion,net=s.runner()
    a,c,b=fusion.candidate.evidence(im)
    raw=fusion.candidate.filtered(a,c,im,128)[0]
    joint=bool(fusion.screen_flags(im,a,c)['joint'])
    prior_veto=joint and ref.gate(im,a,c)
    base=joint and not prior_veto
    reason,values=assess(im,a,c,raw,params) if base else ('inactive',[])
    if reason=='veto' or prior_veto:
        mask=np.zeros((n,n),bool)
    else:
        m=s.new_map(im,a,c,net)
        mask=fusion.variants(im,a,c,b,m,side=n)['joint']
    flag=base and reason!='veto'
    if n==128: assert s.flag(mask)==int(flag)
    return mask,dict(research=True,grid=n,A_filtered=bool(s.flag(raw)),joint_veto=base,alert=flag,reason=reason,scores=values,threshold=params[1],pixels=int(mask.sum()))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--grid',choices=(128,512),type=int,default=512)
    p.add_argument('--conservative',action='store_true')
    args=p.parse_args()
    if args.output.exists() or args.output.suffix.lower()!='.png':p.error('Specify a fresh PNG path')
    mask,info=predict(s.read_rgb(args.image),args.grid,args.conservative)
    with args.output.open('xb') as f:
        Image.fromarray(mask.astype('uint8')*255).save(f,format='PNG')
    print(json.dumps(info))
