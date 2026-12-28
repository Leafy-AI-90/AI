"""Local inference for visual symptom research. No labels or calibration files at inference."""
from pathlib import Path
import argparse,json,sys
from PIL import Image,ImageOps
from glare import vetoes
from debris import reject
from candidates import policy,np
here=Path(__file__).resolve().parent
outputs=here.parents[1]
sys.path.insert(0,str(outputs/'09_Reviewed'/'Code'))
from eval_fixed import model,inp,forward,torch
def filtered(o,c,im,side):
    baseline=policy.masks(o,o,c,side,['guard'])['guard']
    reasons=vetoes(o,c,im)
    if reasons['bright_union']:
        return np.zeros_like(baseline), 'bright frame veto' if reasons['bright_rim'] else 'chromatic frame veto'
    removal=reject(im,baseline)
    return baseline & ~removal, 'detached component' if removal.any() else 'unchanged'
def read_image(path,decoder):
    with Image.open(path) as source:
        if decoder=='screen':
            source.draft('RGB',(480,480))
            return source.convert('RGB')
        if decoder=='native':return ImageOps.exif_transpose(source).convert('RGB')
        raise ValueError('Choose native or screen')
@torch.inference_mode()
def predict(im,grid,models=None):
    if grid not in (128,512):raise ValueError('Grid must be 128 or 512')
    if models is None:models=[model(t) for t in ('res512','res256')]
    maps=[forward(e,h,inp(im,side)[None])[0,0].numpy() for e,h,_,side in models]
    pred,reason=filtered(*maps,im,grid)
    screen=filtered(*maps,im,128)[0] if grid!=128 else pred
    before=policy.masks(maps[0],maps[0],maps[1],128,['guard'])['guard']
    def area(m):return int(policy.regions(m)[1][1:].max(initial=0))
    n=area(screen)
    return pred,dict(method='bright_union_debris',grid=grid,pixels=int(pred.sum()),largest_at128=n,guard_largest_at128=area(before),alert=n>=8,reason=reason)
def main(argv=None,models=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('photo',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--grid',type=int,choices=[128,512],default=512)
    p.add_argument('--decode',choices=['native','screen'],default='native')
    a=p.parse_args(argv)
    if a.output.suffix.lower()!='.png':p.error('Output requires a new .png file')
    if a.output.exists():p.error('Output already exists')
    im=read_image(a.photo,a.decode)
    pred,result=predict(im,a.grid,models)
    with a.output.open('xb') as f:Image.fromarray(pred.astype('uint8')*255).save(f,format='PNG')
    result.update(decode=a.decode,decoded_size=list(im.size))
    print(json.dumps(result),flush=True)
    return result
if __name__=='__main__':main()
