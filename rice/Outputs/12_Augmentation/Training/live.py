"""Read a locked experimental checkpoint. No labels, source name or training data feed prediction."""
from pathlib import Path
import argparse,sys,json,hashlib
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root/'Benchmark'))
from decision import modes,decisions,alert,np,policy,filtered
from infer import read_image
from paired import paired_mask
modes=modes+['de']
from eval_fixed import readmodel,model,torch,Image,inp,forward
torch.set_num_threads(4)
arms=['A','B','C','D','E','legacy']
def load_arm(arm):
    p=here/arm
    d=json.loads((p/'locked.json').read_text(encoding='utf-8-sig'))
    f=p/'model.safetensors'
    if d['threshold']!=.90 or d['side']!=512 or hashlib.sha256(f.read_bytes()).hexdigest()!=d['hash']:
        raise ValueError('Unverified model files')
    return readmodel(f)
def selection(arm=None,mode=None):
    if arm or mode:
        if not(arm and mode):raise ValueError('Provide both model and mode for an explicit experiment')
        return arm,mode,'explicit'
    p=root/'selected.json'
    if not p.exists():return 'A','filtered','selection file absent, using the previous pipeline'
    d=json.loads(p.read_text(encoding='utf-8-sig'))
    if d['model'] not in arms or d['mode'] not in modes:raise ValueError('Invalid selection file')
    return d['model'],d['mode'],'selected.json'
@torch.inference_mode()
def predict(im,arm,mode,grid):
    if arm not in arms or mode not in modes or grid not in (128,512):raise ValueError('Bad inference arguments')
    def prob(pair,side):
        e,h=pair[:2];return forward(e,h,inp(im,side)[None])[0,0].numpy()
    new=prob(load_arm(arm),512)
    if mode=='de':
        if arm!='E':raise ValueError('Paired mode de requires model E')
        d=prob(load_arm('D'),512)
    if mode!='raw':context=prob(model('res256'),256)
    if mode not in ['raw','filtered']:old=prob(load_arm('A'),512) if arm!='A' else new
    def mask(side):
        if mode=='raw':return policy.project(new,side)>=.90
        if mode=='filtered':return filtered(new,context,im,side)[0]
        if mode=='de':return paired_mask(d,new,old,context,im,side)
        return decisions(new,old,context,im,side)[mode]
    pred=mask(grid)
    legacy=pred if grid==128 else mask(128)
    return pred,dict(model=arm,mode=mode,grid=grid,pixels=int(pred.sum()),largest_at128=int(policy.regions(legacy)[1][1:].max(initial=0)),alert=bool(alert(legacy)))
def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('photo',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--model',choices=arms);p.add_argument('--mode',choices=modes)
    p.add_argument('--grid',type=int,choices=[128,512],default=512)
    p.add_argument('--decode',choices=['native','screen'],default='native')
    a=p.parse_args(argv)
    if a.output.suffix.lower()!='.png' or a.output.exists():p.error('Provide an unused output path ending in .png')
    arm,mode,reason=selection(a.model,a.mode)
    im=read_image(a.photo,a.decode)
    pred,d=predict(im,arm,mode,a.grid)
    with a.output.open('xb') as f:Image.fromarray(pred.astype('uint8')*255).save(f,format='PNG')
    d.update(decode=a.decode,selection=reason)
    print(json.dumps(d));return d
if __name__=='__main__':main()

