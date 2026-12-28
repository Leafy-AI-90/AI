"""512 px SegFormer B0 encoder fine-tuning. No benchmark, screen or reserved images."""
from pathlib import Path
import sys,random,time,json,shutil,math
here=Path(__file__).resolve().parent
root=here.parents[1]
cache=root/'13_Hard_Negatives/Training/cache'
sys.path.insert(0,str(root/'10_Round2/Training'))
import continual as ref
from continual import torch,F,nn,readmodel,ckpt,savecsv,jsonout,digest,read,maps,raw,Image,np
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment
torch.set_num_threads(6)
A=root/'12_Augmentation/Training/A/model.safetensors'
sha=digest(A.read_bytes())
assert sha=='d5a9ea6de129ed2dd49ee693f14c9cdab7d0ee26bfa0a92813763df9ef3f8014'
seed=1407
epochs=3
rates=[4e-7,7e-7,1e-6,1.5e-6,1.5e-5]
conn=np.ones((3,3),bool)
def dataset():
    X,Y,N,r,dx,dy,db=ref.dataset(512)
    assert r and len(r)==259
    pr=read(cache/'train.csv')
    assert [(a['id'],a['sha']) for a in r]==[(a['id'],a['sha']) for a in pr[:259]]
    assert np.array_equal(Y[:,0].numpy(),np.load(cache/'targets.npy',mmap_mode='r')[:259])
    assert np.array_equal(N[:,0].numpy(),np.load(cache/'clear.npy',mmap_mode='r')[:259])
    assert json.loads((cache/'train_ready.json').read_text())['encoder_sha']==sha
    t=np.load(cache/'train_teacher.npy',mmap_mode='r')
    assert t.shape==(391,512,512)
    old=read(root/'12_Augmentation/Healthy/train.csv')
    assert len(old)==132
    new_path=here.parent/'Healthy/train.csv'
    extra=read(new_path)
    assert extra
    healthy=[];records=[];xx=[]
    for source,rows in [('original',old),('additional',extra)]:
        for a in rows:
            path=root/a['photo']
            assert digest(path.read_bytes())==a['sha256']
            with Image.open(path) as photo:xx.append(raw(photo,512))
            healthy.append(dict(id=a['id'],photo=a['photo'],sha256=a['sha256'],source=a['source'],pool=source))
            records.append(dict(id=a['id'],kind='Healthy',weight=1.,mark_pixels=0,clear_pixels=0,sha=a['sha256']))
    allrows=r+records
    assert len(allrows)==len({a['id'] for a in allrows})==len({a['sha'] for a in allrows})
    assert not {a['sha'] for a in allrows}&{a['sha'] for a in read(cache/'dev.csv')}
    savecsv(here/'logs/healthy.csv',healthy)
    savecsv(here/'logs/train.csv',allrows)
    W=torch.zeros_like(Y[:,0],dtype=torch.float32)
    stats=[]
    for i,row in enumerate(r):
        if row['kind']=='Brownspot':continue
        z,n=label(Y[i,0].numpy(),conn)
        area=np.bincount(z.ravel())[1:]
        emphasis=1.+(area<512)*1.+(area<=64)*.5
        W[i]=torch.from_numpy(np.r_[0.,emphasis/area/emphasis.sum()][z])
        stats.append(dict(id=row['id'],components=n,small=int((area<512).sum()),tiny=int((area<=64).sum())))
        assert abs(W[i].sum().item()-1)<1e-5
    savecsv(here/'logs/components.csv',stats)
    print('Images',len(r),len(old),len(extra),'components',sum(a['components'] for a in stats),'small',sum(a['small'] for a in stats),flush=True)
    return torch.cat([X,torch.stack(xx)]),Y[:,0],N[:,0],W,t,allrows,dx,dy,db
def schedule(rr):
    gen=random.Random(seed)
    for ep in range(1,epochs+1):
        groups=[[i for i,r in enumerate(rr) if r['kind']==kind] for kind in ['Blast','Brownspot','approved','Healthy']]
        for g in groups:gen.shuffle(g)
        q,rem=divmod(len(groups[3]),33)
        order=list(range(33));gen.shuffle(order)
        for k in order:
            sizes=2+(k<5),3-(k<6),3-(6<=k<10),q+(k<rem)
            yield ep,[a.pop() for a,n in zip(groups,sizes) for _ in range(n)],sizes
        assert not any(groups)
def transform(ep,j,x,y,n,w,t):
    gen=random.Random(seed+ep*100000+j)
    rot=gen.randrange(4);flip=gen.randrange(2)
    def geom(a):
        b=torch.rot90(a,rot,(-2,-1))
        return b.flip(-1) if flip else b
    v=geom(x[j]).float()/255
    span=512;left=top=0
    if j>=259:
        span=gen.randint(434,512)
        left=gen.randint(0,512-span);top=gen.randint(0,512-span)
        v=F.interpolate(v[:,top:top+span,left:left+span][None],512,mode='bilinear',align_corners=False)[0]
        gain=gen.uniform(.87,1.13);gamma=gen.uniform(.88,1.12);rgb=[gen.uniform(.945,1.055) for _ in range(3)]
        blur=gen.random()<.15
        if blur:v=F.avg_pool2d(F.pad(v[None],(1,1,1,1),mode='reflect'),3,stride=1)[0]
        lab=None
    else:
        gain=gen.uniform(.95,1.05);gamma=gen.uniform(.96,1.04);rgb=[gen.uniform(.98,1.02) for _ in range(3)]
        blur=False
        lab=geom(torch.stack([y[j].float(),n[j].float(),w[j],torch.tensor(t[j])]))
        assert int(lab[0].sum())==int(y[j].sum()) and int(lab[1].sum())==int(n[j].sum())
    v=(v.clamp(0,1).pow(gamma)*gain*v.new_tensor(rgb)[:,None,None]).clamp(0,1)
    log=dict(rot90=rot,flip=flip,span=span,left=left,top=top,gain=gain,gamma=gamma,rgb=rgb,blur=int(blur),pixel_hash=digest(v.numpy().tobytes()))
    return v,lab,log
def matched(p,y,b):
    hit=set();flags=set();total=0
    for i in np.where(b.numpy())[0]:
        gt,k=label(y[i,0].numpy(),conn)
        out,n=label(p[i,0].numpy()>=.90,conn)
        tab=np.bincount((gt*(n+1)+out).ravel(),minlength=(k+1)*(n+1)).reshape(k+1,n+1)
        area=tab.sum(1)[1:]
        total+=int((area<32).sum())
        if tab.sum(0)[1:].max(initial=0)>=8:flags.add(i)
        inter=tab[1:,1:]
        q=inter/np.maximum(area[:,None]+tab.sum(0)[None,1:]-inter,1)
        rr,cc=linear_sum_assignment(q,maximize=True)
        hit.update((i,j) for j in rr[(q[rr,cc]>=.5)&(area[rr]<32)])
    return hit,flags,total
@torch.inference_mode()
def dev(enc,h,x,y,b,prior=None):
    enc.eval();h.eval()
    q=torch.cat([F.interpolate(h(maps(enc,v)).sigmoid(),128,mode='bilinear',align_corners=False) for v in x.split(6)])
    m=ref.metrics(q,y,b,.90)
    hit,flags,total=matched(q,y,b)
    old,photo=prior if prior is not None else (hit,flags)
    m.update(small=len(hit),total_small=total,lost_small=len(old-hit),alerted=len(flags),lost_alerts=len(photo-flags))
    m['score']+=.15*len(hit)/max(1,total)-.2*len(photo-flags)/max(1,len(photo))-.1*len(old-hit)/max(1,len(old))
    return m,(hit,flags)
def masked(v,m):return (v*m).sum((-2,-1))/m.sum((-2,-1)).clamp_min(1)
def positive(z,m,w,t):
    # Anchor strong A predictions only on confirmed foreground. Preserve support under light perturbation.
    balanced=(F.softplus(-z)*w).sum((-2,-1))
    keep=masked((t-z.sigmoid()).relu().square(),(t>=.9)*m)
    return balanced,keep
def stages(enc):
    groups=[[] for _ in range(4)]
    for name,p in enc.named_parameters():
        k=int(name.split('.')[2])
        groups[k].append(p)
    assert all(groups)
    return groups
def fit(ft,data):
    x,y,n,w,t,rr,dx,dy,db=data
    arm='FT' if ft else 'control'
    out=here if ft else here/'control'
    assert not (out/'locked.json').exists()
    for f in ['logs','epochs']:(out/f).mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    enc,h=readmodel(A)
    enc.eval().requires_grad_(ft);h.requires_grad_(True)
    groups=stages(enc)+[list(h.parameters())]
    initial=[[p.detach().clone() for p in g] for g in groups]
    m,baseline=dev(enc,h,dx,dy,db)
    assert abs(m['iou']-.5283755024828565)<1e-6
    print(arm,'A dev',m,flush=True)
    jsonout(out/'logs/initial.json',m)
    opt=torch.optim.AdamW([dict(params=g,lr=r) for g,r in zip(groups,rates) if g[0].requires_grad],weight_decay=.01)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:.1+.45*(1+math.cos(math.pi*k/(33*epochs))))
    trainable=[p for g in groups for p in g if p.requires_grad]
    jsonout(out/'settings.json',dict(side=512,arm=arm,epochs=epochs,stage_and_head_rates=rates if ft else [0]*4+rates[-1:],groups=[sum(p.numel() for p in g) for g in groups],trainable=sum(p.numel() for p in trainable),seed=seed,baseline_sha=sha,new_data_sha=digest((here.parent/'Healthy/train.csv').read_bytes()),input_manifest_sha=digest((here/'logs/train.csv').read_bytes())))
    tic=time.time()
    hist=[];log=[];losses=[]
    for step,(ep,idx,sizes) in enumerate(schedule(rr),1):
        h.train()
        torch.manual_seed(seed+step)
        batch=[transform(ep,j,x,y,n,w,t) for j in idx]
        nb,no,na,nh=sizes
        images=torch.stack([a[0] for a in batch])
        yy,nnn,ww,tt=torch.stack([a[1] for a in batch[:-nh]]).unbind(1)
        ya,yb,yc=yy.split((nb,no,na))
        opt.zero_grad(set_to_none=True)
        z=h(maps(enc,images[:-nh]))[:,0]
        a,b,c=z.split((nb,no,na))
        p=a.sigmoid()
        dense=F.binary_cross_entropy_with_logits(a,ya,pos_weight=z.new_tensor(3.))+1-((2*(p*ya).sum((1,2))+1)/((p+ya).sum((1,2))+1)).mean()
        ba,ka=positive(a,ya,ww[:nb],tt[:nb])
        bc,kc=positive(c,yc,ww[-na:],tt[-na:])
        weight=z.new_tensor([float(rr[j]['weight']) for j in idx[nb+no:-nh]])
        partial=(weight*(.4*masked(F.softplus(-c),yc)+.6*bc+1.25*masked(F.softplus(c),nnn[-na:]))).mean()
        keep=.5*(ka.mean()+(weight*kc).mean())
        brown=masked(F.softplus(b),yb).mean()
        main=dense+.045*ba.mean()+.05*partial+1.5*keep+.15*brown
        main.backward()
        d=h(maps(enc,images[-nh:]))[:,0]
        # Uniform plus small, bounded contribution from the top 1% of current healthy pixels.
        top=F.softplus(d.flatten(1).topk(2621,dim=1).values).mean()
        health=.055*F.softplus(d).mean()+.012*top
        health.backward()
        if step==1:
            assert all(p.grad is not None for p in trainable)
            assert all(any(p.grad.abs().max()>0 for p in g) for g in (groups if ft else groups[-1:]))
        nn.utils.clip_grad_norm_(trainable,5,error_if_nonfinite=True)
        opt.step();sched.step()
        losses.append([main.item()+health.item(),keep.item(),partial.item(),health.item(),top.item()])
        log.extend(dict(epoch=ep,step=step,id=rr[j]['id'],kind=rr[j]['kind'],**a[2]) for j,a in zip(idx,batch))
        if step in [1,3] or step%5==0:
            print(arm,step,round(time.time()-tic,1),flush=True)
            jsonout(out/'logs/progress.json',dict(step=step,total=epochs*33,elapsed=round(time.time()-tic,1)))
        if step%33:continue
        assert len({r['id'] for r in log[-len(rr):]})==len(rr)
        metrics,_=dev(enc,h,dx,dy,db,baseline)
        snap=out/'epochs'/f'epoch_{ep:02d}.safetensors'
        ckpt(snap,enc,h,.90)
        summary=dict(zip(['loss','keep','partial','healthy','top'],np.mean(losses,axis=0).tolist()))
        row=dict(epoch=ep,**metrics,**summary,hash=digest(snap.read_bytes()),elapsed=round(time.time()-tic,1))
        hist.append(row);losses=[]
        savecsv(out/'logs/history.csv',hist);savecsv(out/'logs/exposures.csv',log)
        print(arm,'epoch',ep,row,flush=True)
    selected=max(hist,key=lambda a:a['score'])
    path=out/'model.safetensors'
    shutil.copyfile(out/'epochs'/f"epoch_{selected['epoch']:02d}.safetensors",path)
    assert digest(path.read_bytes())==selected['hash']
    e2,h2=readmodel(path)
    assert abs(dev(e2,h2,dx,dy,db,baseline)[0]['score']-selected['score'])<1e-7
    changes=[];counts=[]
    for g,old in zip(stages(e2)+[list(h2.parameters())],initial):
        delta=[(p.detach()-q).abs().max().item() for p,q in zip(g,old)]
        changes.append(max(delta));counts.append(sum(v>0 for v in delta))
    assert changes[-1]>0 and all((v>0)==ft for v in changes[:-1])
    if not ft:assert (here/'logs/exposures.csv').read_bytes()==(out/'logs/exposures.csv').read_bytes()
    lock=dict(**selected,arm=arm,side=512,initial=sha,epochs=epochs,trained_steps=epochs*33,chosen_steps=selected['epoch']*33,distinct=len(rr),total_exposures=len(log),encoder_stage_changes=changes[:-1],head_change=changes[-1],changed_tensors=counts,total_seconds=round(time.time()-tic,1))
    tmp=out/'pending.json';jsonout(tmp,lock);tmp.replace(out/'locked.json')
    print('LOCKED',lock,flush=True)
if __name__=='__main__':
    (here/'logs').mkdir(parents=True,exist_ok=True)
    assert not (here/'locked.json').exists()
    data=dataset()
    fit(True,data)
    fit(False,data)

