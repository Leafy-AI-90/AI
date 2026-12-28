"""Paired CPU experiments. No validation benchmark or test access here."""
import ast, random, time
from train import ckpt, readmodel, extend, load, choose
from net import *
here=Path(__file__).resolve().parent
published=here.parent
root=published.parent
seed=123
epochs=4
batches=30
def read(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def raw(image,side):
    return torch.from_numpy(np.array(image.convert('RGB').resize((side,side),Image.Resampling.BICUBIC))).permute(2,0,1)
def prep(image,side):return raw(image,side).float()/255
def maps(enc,x):
    side=x.shape[-1]
    x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    feat=enc(pixel_values=x,output_hidden_states=True).hidden_states
    assert [tuple(t.shape[1:]) for t in feat]==[(c,side//s,side//s) for c,s in [(32,4),(64,8),(160,16),(256,32)]]
    return [F.pixel_unshuffle(F.avg_pool2d(x,2),2),*feat]
def weights(path,key):
    assert digest(path.read_bytes())==key,path
    return Image.open(path).convert('L')
def msk(m,side):
    return torch.tensor(np.asarray(m.resize((side,side),Image.Resampling.NEAREST))>127)[None]
def extra(r,prev,coords):
    uid=r['id'];p=prev[uid]
    path=root/r['photo']
    assert digest(path.read_bytes())==r['image_sha256']==p['hash']
    img=Image.open(path).convert('RGB')
    mark=weights(root/r['mask'],r['mask_sha256'])
    before=weights(root/p['mark'],p['mask_sha'])
    scope=weights(root/p['valid_or_ignore'],p['scope_sha'])
    v=np.asarray(scope)>127
    clear=Image.fromarray(((~v if int(p['invert']) else v)&(np.asarray(before)<=127)).astype('uint8')*255)
    if p['source']=='Rifat':
        canvas=Image.new('L',(1000,1000))
        canvas.paste(clear,coords[uid]);clear=canvas.resize(img.size,Image.Resampling.NEAREST)
    assert img.size==mark.size==clear.size and mark.getbbox()
    assert not (np.asarray(clear)&np.asarray(mark)).any()
    return img,mark,clear
def dataset(side):
    d=ds();extend(d)
    fit=[r for r in d.rows if r['role']=='fit']
    dev=[r for r in d.rows if r['role']=='dev']
    assert fit==read(root/'04_Models/encoder/training.csv') and len(fit)==164 and len(dev)==30
    review=read(published/'approved.csv')
    assert all(r['approved_v1']=='1' for r in review)
    prev={r['id']:r for r in read(root/'04_Models/all95/additional.csv') if r['status']=='fit'}
    claim={r['id']:r['mask_sha256'] for r in read(root/'08_Small_Lesions/Review/annotations.csv')}
    assert len(review)==len({r['id'] for r in review})==76
    assert all(claim[r['id']]==r['mask_sha256'] for r in review)
    photos=[r['image_sha256'] for r in review]
    assert len(set(photos))==76 and not set(photos)&{r['sha'] for r in d.rows}
    xy={r['id']:ast.literal_eval(r['crop_xy']) for r in read(root/'03_Annotations/Rifat/manifest.csv')}
    X=torch.empty((240,3,side,side),dtype=torch.uint8);Y=torch.empty((240,1,side,side),dtype=torch.bool);N=torch.zeros_like(Y)
    dataset=[]
    for i,r in enumerate(fit+review):
        if i<len(fit):im,m=d.pair(r);kind=r['label'];hashkey=r['sha']
        else:
            im,m,clear=extra(r,prev,xy);kind='approved';hashkey=r['image_sha256']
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
        # 71 blast, 93 brown, 76 partial per epoch. Each batch has eight.
        for k in order:
            sizes=(2+(k<11),3+(k>=27),2+(11<=k<27))
            yield ep,[a.pop() for a,n in zip(g,sizes) for _ in range(n)],sizes
        assert not any(g)
@torch.no_grad()
def validate(e,h,dx,dy,db):
    q=torch.cat([probs(h.eval(),maps(e,b)) for b in dx.split(8)])
    return choose(q,dy,db)
def fit(side):
    out=here/f'res{side}'
    tick=time.time()
    print('Preparing',side,flush=True)
    X,Y,N,records,dx,dy,db=dataset(side)
    out.mkdir(exist_ok=False)
    savecsv(out/'training.csv',records)
    torch.manual_seed(seed)
    enc,h,t=load('run02')
    enc.requires_grad_(True).eval()
    aug=torch.Generator().manual_seed(seed+7)
    initial={k:v.detach().clone() for k,v in enc.named_parameters()}
    opt=torch.optim.AdamW([dict(params=h.parameters(),lr=.0005),dict(params=enc.parameters(),lr=.00004)],weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=batches*epochs,eta_min=.000002)
    jsonout(out/'settings.json',dict(seed=seed,side=side,epochs=epochs,batches=batches,initial='run02',source_sha=digest((published/'approved.csv').read_bytes()),trainable_encoder=sum(p.numel() for p in enc.parameters()),trainable_head=sum(p.numel() for p in h.parameters()),selection='dev IoU - 0.5 * brown overlap at 128',approved=76,base=164,lr=[.0005,.00004],partial_weight=.025))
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
        color=.93+.14*torch.rand((8,3,1,1),generator=aug)
        lum=.83+.34*torch.rand((8,1,1,1),generator=aug)
        x=(((x-.4)*lum+.4)*color).clamp(0,1)
        opt.zero_grad(set_to_none=True)
        z=h(maps(enc,x))
        a,b,c=z.split((nb,nc,na))
        mark,other,pos=y.split((nb,nc,na))
        prob=a.sigmoid()
        loss=F.binary_cross_entropy_with_logits(a,mark,pos_weight=z.new_tensor(3.))
        loss=loss+1-((2*(prob*mark).sum((1,2,3))+1)/((prob+mark).sum((1,2,3))+1)).mean()
        loss=loss+.12*(F.softplus(b)*other).sum()/other.sum().clamp_min(1)
        neg=n[-na:];w=z.new_tensor([records[k]['weight'] for k in idx[-na:]])
        def masked(signal,targets):return (targets*signal).sum((1,2,3))/targets.sum((1,2,3)).clamp_min(1)
        loss=loss+.025*((masked(F.softplus(-c),pos)+masked(F.softplus(c),neg))*w).mean()
        loss.backward()
        if step==1:assert all(p.grad is not None for p in enc.parameters())
        nn.utils.clip_grad_norm_(list(enc.parameters())+list(h.parameters()),5,error_if_nonfinite=True)
        opt.step();sched.step()
        losses.append(loss.item())
        used.extend(dict(epoch=ep,step=step,id=records[j]['id']) for j in idx)
        if step%10==0:print('Step',side,step,'seconds',round(time.time()-start,1),flush=True)
        if step%batches:continue
        assert len(set(r['id'] for r in used[-240:]))==240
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
    lock=dict(**chosen,hash=digest((out/'model.safetensors').read_bytes()),side=side,encoder_stage_changes=changes,exposures=chosen['epoch']*240,distinct_ids=240,total_seconds=round(time.time()-tick,2))
    jsonout(out/'locked.json',lock)
    print('Locked',lock,flush=True)
if __name__=='__main__':
    import sys
    for side in map(int,sys.argv[1:]):
        assert side in [256,512]
        fit(side)

