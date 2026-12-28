"""Encoder trial. Run fit first, then evaluate.py with the frozen configuration."""
from pathlib import Path
import sys,os,csv,hashlib,io,json,time,random,copy
R=Path(__file__).resolve().parent
R=R/'Whole'
R.mkdir(exist_ok=True)
O=R.parent.parent
OLD=O/'17_Multiscale'
B=OLD/'Blind/Benchmark'
sys.path[:0]=[str(O/'06_Code/core'),str(O.parent/'RicePilot/Training/.deps')]
os.environ.update(HF_HUB_OFFLINE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='5')
from data import ds
from PIL import Image,ImageOps
import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn
import torch.nn.functional as F
from transformers import SegformerModel,SegformerConfig
from safetensors.torch import save_file,load_file
torch.set_num_threads(5)
torch.set_num_interop_threads(1)
SEEDS=(3101,3102,3103)
CHECKS=(1,2,4,8,16)
ENC=O/'12_Augmentation/Training/A/model.safetensors'
start=time.monotonic()
def log(*msg):print(round(time.monotonic()-start,1),*msg,flush=True)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,rows):
    with (R/p).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def check(p,digest):
    raw=p.read_bytes()
    assert sha(raw)==digest,p
    return raw
def rgb(raw):
    with Image.open(io.BytesIO(raw)) as im:return ImageOps.exif_transpose(im).convert('RGB')
def roster():
    rr=read(OLD/'Training/logs/roster.csv')
    assert len(rr)==len({r['sha'] for r in rr})==507
    assert not set(r['fold_group'] for r in rr if r['role']=='fit')&set(r['fold_group'] for r in rr if r['role']=='dev')
    d=ds()
    paired={r['id']:r for r in read(O/'04_Models/encoder/training.csv')+[q for q in d.rows if q['role']=='dev']}
    partial={r['id']:r for r in read(O/'10_Round2/approved.csv')}
    healthy={r['id']:r for r in read(O/'15_Boundaries/Training/logs/healthy.csv')}
    assert not {r['sha'] for r in rr}&{q['sha'] for q in d.rows if q['role'] in ('primary','challenge','external','hold')}
    assert not {r['id'] for r in rr}&{q['id'] for q in read(B/'screen_photos.csv')}
    for r in rr:
        uid=r['id'];mark=known=None
        if uid in paired:
            q=paired[uid];raw=d.read(q['photo'])
            mark=Image.open(io.BytesIO(d.read(q['mask']))).convert('L')
        elif uid in partial:
            q=partial[uid];raw=(O/q['photo']).read_bytes()
            def label(k):return Image.open(io.BytesIO(check(O/q[k],q[k+'_sha256']))).convert('L')
            mark,known=label('mask'),label('clear')
        else:raw=(O/healthy[uid]['photo']).read_bytes()
        assert sha(raw)==r['sha'],uid
        im=rgb(raw)
        assert im.size==(int(r['width']),int(r['height']))
        if mark:assert im.size==mark.size
        if known:assert mark.size==known.size
        yield r,im,mark,known

def proposals(im):
    # Rank local red-green / darkness excursions inside a green neighbourhood.
    w,h=im.size
    s=min(1,512/max(w,h))
    a=np.asarray(im.resize((round(w*s),round(h*s)),Image.Resampling.BILINEAR),dtype=np.float32)
    r,g,b=a.transpose(2,0,1)
    signal=r-1.65*g+.10*b
    broad=ndi.uniform_filter(signal,19)
    near=ndi.uniform_filter(signal,3)
    green=ndi.uniform_filter(((g>r+3)&(g>b+5)).astype(np.float32),25)
    score=(near-broad)*np.sqrt(green.clip(.015,1))
    valid=(score==ndi.maximum_filter(score,11))&(score>2)
    y,x=np.nonzero(valid)
    order=np.argsort(-score[y,x],kind='stable')[:8]
    return [(int((x[i]+.5)/s),int((y[i]+.5)/s)) for i in order] or [(w//2,h//2)]
def box(x,y,s):return x-s//2,y-s//2,x+s//2,y+s//2
def views(im,x,y):
    return np.stack([np.asarray(im.crop(box(x,y,64))),np.asarray(im.crop(box(x,y,256)).resize((64,64),Image.Resampling.BILINEAR)),np.asarray(im.resize((64,64),Image.Resampling.BILINEAR))])
def centers(mark,rng):
    # Weight small lesions equally within each size stratum, cap samples per photo.
    s=min(1,1024/max(mark.size))
    m=np.asarray(mark.resize(tuple(round(v*s) for v in mark.size),Image.Resampling.NEAREST))>127
    labels,n=ndi.label(m,np.ones((3,3)))
    if n==0:return [tuple((a+b)//2 for a,b in zip(mark.getbbox()[:2],mark.getbbox()[2:]))]*2
    area=np.bincount(labels.ravel())[1:]*(512**2/m.size)
    result=[]
    for pool in (np.where(area<=64)[0],np.where(area<512)[0]):
        k=rng.choice(pool) if len(pool) else rng.randrange(n)
        y,x=np.nonzero(labels==k+1)
        j=np.argmin((x-x.mean())**2+(y-y.mean())**2)
        result.append((int((x[j]+.5)/s),int((y[j]+.5)/s)))
    return result
def crops():
    rng=random.Random(3166)
    raw=[];masks=[];valid=[];rows=[]
    for r,im,mark,known in roster():
        fit=r['role']=='fit';pos=r['kind'] in ('Blast','approved')
        if fit and pos:pts=centers(mark,rng)
        else:
            pts=proposals(im)
            if fit:pts=[pts[0],rng.choice(pts)]
        for x,y in pts:
            t=0
            if fit:
                x+=rng.randint(-6,6);y+=rng.randint(-6,6);t=rng.randrange(8)
            a=views(im,x,y)
            b=box(x,y,64)
            m=np.asarray(mark.crop(b))>127 if pos else np.zeros((64,64),bool)
            v=m|(np.asarray(known.crop(b))>127) if known else np.ones_like(m)
            def aug(z):
                q=np.rot90(z,t%4)
                return q[::-1] if t>=4 else q
            raw.append(np.stack([aug(z) for z in a]));masks.append(aug(m));valid.append(aug(v))
            rows.append(dict(id=r['id'],group=r['fold_group'],source=r['source'],role=r['role'],kind=r['kind'],x=x,y=y,transform=t,positive=int(m.sum()),known=int(v.sum()),prior_A_fit=r['seen_in_A_fit']))
    save('crops.csv',rows)
    return np.stack(raw),torch.tensor(np.stack(masks)).float(),torch.tensor(np.stack(valid)).float(),rows

def backbone():
    check(ENC,json.loads((ENC.parent/'locked.json').read_text())['hash'])
    enc=SegformerModel(SegformerConfig.from_pretrained(str(O/'06_Code/core/backbone'),local_files_only=True))
    enc.load_state_dict({k[8:]:v for k,v in load_file(str(ENC)).items() if k.startswith('encoder.')})
    return enc.eval().requires_grad_(False)
@torch.no_grad()
def features(enc,raw):
    out=[]
    for i in range(0,len(raw),48):
        x=torch.tensor(raw[i:i+48]).permute(0,1,4,2,3).float()/255
        x=(x-x.new_tensor([.485,.456,.406])[None,None,:,None,None])/x.new_tensor([.229,.224,.225])[None,None,:,None,None]
        a,b,c,d=enc(x.flatten(0,1),output_hidden_states=True).hidden_states
        # Fine detail, mid scale, paired pre-stage-four features and cached frozen output.
        out.append((torch.cat((a[::3],F.pixel_unshuffle(x[:,0],4)),1),b[::3],c.unflatten(0,(-1,3)),d.unflatten(0,(-1,3))))
    return tuple(torch.cat(q) for q in zip(*out))
class Branch(nn.Module):
    def __init__(self,enc,unfreeze):
        super().__init__()
        self.live=unfreeze
        e=enc.encoder
        self.stage=copy.deepcopy(nn.ModuleList([e.patch_embeddings[-1],e.block[-1],e.layer_norm[-1]])).requires_grad_(unfreeze)
        self.verify=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,48),nn.SiLU(),nn.Linear(48,1))
        self.local=nn.Sequential(nn.Conv2d(144,32,1),nn.GroupNorm(4,32),nn.SiLU())
        self.film=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,32))
        self.decode=nn.Sequential(nn.Conv2d(32,32,3,padding=1),nn.GroupNorm(4,32),nn.SiLU(),nn.Conv2d(32,16,1),nn.PixelShuffle(4))
    def latent(self,c):
        patch,blocks,norm=self.stage
        v,h,w=patch(c.flatten(0,1))
        for b in blocks:v=b(v,h,w,False)[0]
        return norm(v).transpose(1,2).reshape(-1,3,256,h,w)
    def forward(self,f):
        a,b,c,d=f
        z=self.latent(c) if self.live else d
        z=z.mean((-2,-1)).flatten(1)
        score=self.verify(z).flatten()
        local=self.local(torch.cat((a,F.interpolate(b,scale_factor=2,mode='bilinear',align_corners=False)),1))
        return self.decode(local+self.film(z)[:,:,None,None])[:,0],score
def subset(f,idx):return tuple(t[idx] for t in f)
@torch.no_grad()
def predict(model,f):
    return tuple(torch.cat(col).sigmoid() for col in zip(*(model(subset(f,slice(i,i+64))) for i in range(0,len(f[0]),64))))
def train():
    enc=backbone();log('Loaded A')
    x,y,v,rows=crops();log('crops',len(rows))
    feat=features(enc,x);del x
    fit=[i for i,r in enumerate(rows) if r['role']=='fit' and r['known']>0]
    pos=[i for i in fit if rows[i]['positive']>0]
    neg=[i for i in fit if rows[i]['kind'] in ('Healthy','Brownspot')]
    dev=[i for i,r in enumerate(rows) if r['role']=='dev']
    assert len({rows[i]['id'] for i in dev})==68
    devf=subset(feat,dev);dy=y[dev];dn=torch.tensor([rows[i]['kind']!='Blast' for i in dev])
    label=(y.sum((1,2))>0).float()
    log('Cached',len(pos),len(neg),len(dev))
    history=[];locked={}
    def groups(indices):
        g={}
        for i in indices:g.setdefault(rows[i]['group'],[]).append(i)
        return list(g.values())
    gp,gn=groups(pos),groups(neg)
    for seed in SEEDS:
        for live in (False,True):
            tag=('stage4' if live else 'frozen')+'_'+str(seed)
            torch.manual_seed(seed);rng=random.Random(seed)
            model=Branch(enc,live).eval()
            with torch.no_grad():
                assert torch.allclose(model.latent(feat[2][:8]),feat[3][:8],atol=1e-5)
            initial=[p.detach().clone() for p in model.stage.parameters()]
            p=[p for k,p in model.named_parameters() if not k.startswith('stage.')]
            params=[dict(params=p,lr=.002)]
            if live:params.append(dict(params=model.stage.parameters(),lr=.00002))
            opt=torch.optim.AdamW(params,weight_decay=.01)
            best=-1e9
            for epoch in range(1,17):
                losses=[]
                # Eight steps of 16 + 16 distinct source groups per mini-batch.
                for _ in range(8):
                    idx=[rng.choice(g) for pool in (gp,gn) for g in rng.sample(pool,16)]
                    m,s=model(subset(feat,idx));target=y[idx];valid=v[idx]
                    bce=F.binary_cross_entropy_with_logits(m,target,reduction='none',pos_weight=torch.tensor(5.))
                    ce=((bce*valid).sum((1,2))/valid.sum((1,2)).clamp_min(256)).mean()
                    q=m.sigmoid()[:16]*valid[:16];t=target[:16]
                    dice=1-((2*(q*t).sum((1,2))+1)/(q.sum((1,2))+t.sum((1,2))+1)).mean()
                    loss=ce+dice+.45*F.binary_cross_entropy_with_logits(s,label[idx])
                    opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
                    losses.append(float(loss.detach()))
                if epoch not in CHECKS:continue
                pm,ps=predict(model,devf)
                # Calibrate segmentation on dev candidate masks and verification at zero dev negative alerts.
                gate=max(.5,float(ps[dn].max()))
                active=ps>gate
                hit=(dy.sum((1,2))>0)&active
                true=int(hit.sum());false=int((active&~hit).sum())
                def value(t):
                    p=(pm[~dn]>=t)&active[~dn,None,None];a=dy[~dn].bool()
                    return float(2*(p&a).sum()/(p.sum()+a.sum()).clamp_min(1))
                dice,threshold=max((value(t),t) for t in (.35,.5,.65,.8,.9))
                metric=dice+.001*(true-false)-.01*float(F.binary_cross_entropy(ps,(dy.sum((1,2))>0).float()))
                delta=float(sum((a-b.detach()).square().sum() for a,b in zip(initial,model.stage.parameters()))**.5)
                assert (delta>0)==live
                row=dict(model=tag,seed=seed,epoch=epoch,train_loss=np.mean(losses),dev_dice=dice,dev_true_windows=true,dev_empty_windows=false,dev_negative_windows=int(active[dn].sum()),gate=gate,threshold=threshold,objective=metric,stage4_L2=delta)
                history.append(row);save('history.csv',history);log(tag,epoch,round(dice,4),true,false,round(delta,5))
                if metric>best:
                    best=metric
                    filename=tag+'.safetensors'
                    save_file({k:a.detach().contiguous() for k,a in model.state_dict().items() if live or not k.startswith('stage.')},str(R/filename))
                    locked[tag]={**row,'sha256':sha((R/filename).read_bytes())}
    chosen=max(('stage4','frozen'),key=lambda a:sum(v['objective'] for k,v in locked.items() if k.startswith(a)))
    meta=dict(chosen=chosen,weights=locked,fit_groups=len(gp)+len(gn),stage4_params=sum(p.numel() for p in model.stage.parameters()),backbone_sha=sha(ENC.read_bytes()),trainer_sha=sha(Path(__file__).read_bytes()),crops_sha=sha((R/'crops.csv').read_bytes()),elapsed=time.monotonic()-start)
    (R/'locked.json').write_text(json.dumps(meta,indent=2))
    log('selection',chosen)
if __name__=='__main__':train()

