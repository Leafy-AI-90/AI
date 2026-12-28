"""Round 2, continual SegFormer B0 + Pyramid fine-tuning, train and development only."""
import random, time,sys
from pathlib import Path
here=Path(__file__).resolve().parent
published=here.parent
root=published.parent
old=root/'09_Reviewed'/'Training'
sys.path.insert(0,str(old))
from train import ckpt, readmodel, extend
from fit import metrics
from net import *
from reviewed import maps,prep,raw,msk,read,weights
seed=123
epochs=2
batches=33
def extra(r):
    path=root/r['photo']
    assert digest(path.read_bytes())==r['image_sha256']
    img=Image.open(path).convert('RGB')
    mark=weights(root/r['mask'],r['mask_sha256'])
    clear=weights(root/r['clear'],r['clear_sha256'])
    assert img.size==mark.size==clear.size and mark.getbbox()
    assert set(np.unique(mark))=={0,255} and set(np.unique(clear))<={0,255}
    assert not (np.asarray(clear)&np.asarray(mark)).any()
    return img,mark,clear
def dataset(side):
    d=ds();extend(d)
    fit=[r for r in d.rows if r['role']=='fit']
    dev=[r for r in d.rows if r['role']=='dev']
    assert fit==read(root/'04_Models/encoder/training.csv') and len(fit)==164 and len(dev)==30
    review=read(published/'approved.csv')
    assert len(review)==len({r['id'] for r in review})==95
    photos=[r['image_sha256'] for r in review]
    assert len(set(photos))==95 and not set(photos)&{r['sha'] for r in d.rows}
    X=torch.empty((259,3,side,side),dtype=torch.uint8);Y=torch.empty((259,1,side,side),dtype=torch.bool);N=torch.zeros_like(Y)
    dataset=[]
    for i,r in enumerate(fit+review):
        if i<len(fit):im,m=d.pair(r);kind=r['label'];hashkey=r['sha']
        else:
            im,m,clear=extra(r);kind='approved';hashkey=r['image_sha256']
            N[i]=msk(clear,side)
        X[i]=raw(im,side);Y[i]=msk(m,side)
        assert Y[i].any(),r['id']
        dataset.append(dict(id=r['id'],kind=kind,sha=hashkey,weight=.5 if r['id'] in ('Hasan0074','Hasan0078') else 1.,mark_pixels=int(Y[i].sum()),clear_pixels=int(N[i].sum())))
    dx=[];dy=[]
    for r in dev:
        im,m=d.pair(r);dx.append(prep(im,side));dy.append(msk(m,128))
    db=torch.tensor([r['label']=='Blast' for r in dev])
    return X,Y,N,dataset,torch.stack(dx),torch.stack(dy).float(),db
def schedule(recs):
    rng=random.Random(seed)
    for ep in range(1,epochs+1):
        g=[[j for j,r in enumerate(recs) if r['kind']==k] for k in ['Blast','Brownspot','approved']]
        for a in g:rng.shuffle(a)
        order=list(range(batches));rng.shuffle(order)
        # 71 blast, 93 brown, 95 approved. Every batch has seven or eight examples.
        for k in order:
            sizes=(2+(k<5),3-(k<6),3-(6<=k<10))
            yield ep,[a.pop() for a,n in zip(g,sizes) for _ in range(n)],sizes
        assert not any(g)
@torch.no_grad()
def validate(e,h,dx,dy,db):
    q=torch.cat([probs(h.eval(),maps(e,b)) for b in dx.split(8)])
    return metrics(q,dy,db,.90)
def fit(side):
    out=here
    tick=time.time()
    print('Preparing',side,flush=True)
    X,Y,N,records,dx,dy,db=dataset(side)
    assert not (out/'model.safetensors').exists()
    savecsv(out/'training.csv',records)
    torch.manual_seed(seed)
    path=old/'res512'/'model.safetensors'
    sha=digest(path.read_bytes())
    assert sha==json.loads((path.parent/'locked.json').read_text())['hash']=='d5a9ea6de129ed2dd49ee693f14c9cdab7d0ee26bfa0a92813763df9ef3f8014'
    enc,h=readmodel(path)
    startdev=validate(enc,h,dx,dy,db)
    jsonout(out/'initial_dev.json',startdev)
    print('Prior checkpoint dev',startdev,flush=True)
    assert abs(startdev['iou']-.5283755024828565)<1e-6
    enc.requires_grad_(True).eval()
    aug=torch.Generator().manual_seed(seed+7)
    initial={k:v.detach().clone() for k,v in enc.named_parameters()}
    opt=torch.optim.AdamW([dict(params=h.parameters(),lr=2e-5),dict(params=enc.parameters(),lr=2e-6)],weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=batches*epochs,eta_min=2e-7)
    jsonout(out/'settings.json',dict(seed=seed,side=side,epochs=epochs,batches=batches,initial='09_Reviewed/Training/res512',initial_hash=sha,source_sha=digest((published/'approved.csv').read_bytes()),trainable_encoder=sum(p.numel() for p in enc.parameters()),trainable_head=sum(p.numel() for p in h.parameters()),selection='dev IoU - 0.5 * brown overlap at 128',approved=95,base=164,lr=[2e-5,2e-6],lr_min=2e-7,threshold=.9,partial_weight=.025,clear_weight=1.25,brown_weight=.15))
    hist=[];used=[];losses=[];best=-100;start=time.time()
    for step,(ep,idx,(nb,nc,na)) in enumerate(schedule(records),1):
        h.train()
        x=X[idx].float()/255;y=Y[idx].float();n=N[idx].float()
        rot=int(torch.randint(4,(1,),generator=aug))
        flip=bool(torch.rand((),generator=aug)<.5)
        def geom(a):
            z=torch.rot90(a,rot,(-2,-1))
            return z.flip(3) if flip else z
        x=geom(x);y=geom(y);n=geom(n)
        color=.93+.14*torch.rand((len(idx),3,1,1),generator=aug)
        lum=.83+.34*torch.rand((len(idx),1,1,1),generator=aug)
        x=(((x-.4)*lum+.4)*color).clamp(0,1)
        opt.zero_grad(set_to_none=True)
        z=h(maps(enc,x))
        a,b,c=z.split((nb,nc,na))
        mark,other,pos=y.split((nb,nc,na))
        prob=a.sigmoid()
        loss=F.binary_cross_entropy_with_logits(a,mark,pos_weight=z.new_tensor(3.))
        loss=loss+1-((2*(prob*mark).sum((1,2,3))+1)/((prob+mark).sum((1,2,3))+1)).mean()
        loss=loss+.15*(F.softplus(b)*other).sum()/other.sum().clamp_min(1)
        neg=n[-na:];w=z.new_tensor([records[k]['weight'] for k in idx[-na:]])
        def masked(signal,targets):return (targets*signal).sum((1,2,3))/targets.sum((1,2,3)).clamp_min(1)
        loss=loss+.025*((masked(F.softplus(-c),pos)+1.25*masked(F.softplus(c),neg))*w).mean()
        loss.backward()
        if step==1:assert all(p.grad is not None for p in enc.parameters())
        nn.utils.clip_grad_norm_(list(enc.parameters())+list(h.parameters()),5,error_if_nonfinite=True)
        opt.step();sched.step()
        losses.append(loss.item())
        used.extend(dict(epoch=ep,step=step,id=records[j]['id']) for j in idx)
        if step%10==0:print('Step',side,step,'seconds',round(time.time()-start,1),flush=True)
        if step%batches:continue
        assert len(set(r['id'] for r in used[-259:]))==259
        m=validate(enc,h,dx,dy,db)
        item=dict(epoch=ep,loss=float(np.mean(losses)),**m,seconds=round(time.time()-start,2))
        hist.append(item);losses=[]
        if m['score']>best:
            best=m['score'];chosen=item
            ckpt(out/'model.safetensors',enc,h,m['threshold'])
        savecsv(out/'history.csv',hist);savecsv(out/'exposures.csv',used)
        print('Epoch',side,item,flush=True)
    ee,hh=readmodel(out/'model.safetensors')
    v=validate(ee,hh,dx,dy,db)
    assert abs(v['score']-chosen['score'])<1e-7
    changes=[abs(ee.encoder.block[i][0].attention.self.query.weight-initial[f'encoder.block.{i}.0.attention.self.query.weight']).max().item() for i in range(4)]
    assert min(changes)>0
    lock=dict(**chosen,hash=digest((out/'model.safetensors').read_bytes()),side=side,encoder_stage_changes=changes,exposures=chosen['epoch']*259,distinct_ids=259,total_seconds=round(time.time()-tick,2))
    jsonout(out/'locked.json',lock)
    print('Locked',lock,flush=True)
if __name__=='__main__':
    fit(512)

