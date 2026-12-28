"""Single-pass matched continuation family. Operates on fit and dev only."""
from pathlib import Path
import sys,math,time,random,shutil
import numpy as np
from scipy.ndimage import label
here=Path(__file__).resolve().parent
base=here.parent.parent
sys.path.insert(0,str(base/'10_Round2'/'Training'))
import continual as ref
from continual import torch,F,nn,seed,readmodel,ckpt,savecsv,jsonout,digest,read,validate,maps,raw,Image
torch.set_num_threads(4)
side=512
def focus_target(y):
    ids,count=label(y[0].numpy(),np.ones((3,3)))
    area=np.bincount(ids.ravel())
    good=np.flatnonzero((area<512)&(area>=1)&(np.arange(len(area))>0))
    if len(good)==0:return None
    k=good[len(good)//2]
    yy,xx=np.where(ids==k)
    return float((xx.mean()+.5)/256-1),float((yy.mean()+.5)/256-1),int(area[k])
def sample(x,y,n,key,arm,kind):
    rng=random.Random(seed+key)
    ident=arm=='legacy'
    ang=rng.randrange(4)*math.pi/2 if ident else rng.uniform(-math.pi,math.pi)
    flip=rng.choice([-1,1])
    zoom=rng.uniform(.85,1.15);cx,cy=rng.uniform(-.1,.1),rng.uniform(-.1,.1)
    target=focus_target(y) if arm in ('D','E') and kind in ('Blast','approved') else None
    if target:
        cx,cy,small=target
        # Include at least half the scene span and keep a modest spatial jitter.
        zoom=rng.uniform(1.45,1.95)
        margin=1.-1./zoom
        cx=np.clip(cx+rng.uniform(-.08,.08),-margin,margin)
        cy=np.clip(cy+rng.uniform(-.08,.08),-margin,margin)
    before=int(y.sum()); prior=int(n.sum())
    cs,sn=math.cos(ang),math.sin(ang)
    fallback=False
    if not ident:
        T=x.new_tensor([[cs*flip/zoom,-sn/zoom,cx],[sn*flip/zoom,cs/zoom,cy]])
        grid=F.affine_grid(T[None],(1,3,512,512),align_corners=False)
        canv=torch.cat((y,n,torch.ones_like(y)),0)
        yt,nt,valid=F.grid_sample(canv[None],grid,mode='nearest',padding_mode='zeros',align_corners=False)[0].split(1)
        if not before or (yt.sum()>=max(1,before*(.2 if target else .6)) and (prior==0 or nt.sum()>=1)):
            xt=F.grid_sample(x[None],grid,mode='bilinear',padding_mode='reflection',align_corners=False)[0]
        else:fallback=True
    if ident or fallback:
        turns=int(round(ang/(math.pi/2)))%4
        def rigid(q):
            z=torch.rot90(q,turns,(-2,-1))
            return z.flip(-1) if flip<0 else z
        xt,yt,nt=rigid(x),rigid(y),rigid(n);valid=torch.ones_like(y)
        ang,zoom,cx,cy=turns*math.pi/2,1,0,0
    cr=random.Random(seed+key+100000)
    gain=1.;gam=1.;contrast=1.;balance=[1.]*3
    if arm in ['C','D','E','legacy']:
        gain=cr.uniform(.83,1.17)
        balance=[cr.uniform(.93,1.07) for i in range(3)]
        if ident:xt=((xt-.4)*gain+.4)*xt.new_tensor(balance)[:,None,None]
        else:
            gam=cr.uniform(.85,1.15);contrast=cr.uniform(.88,1.12)
            xt=((xt.clamp(0,1).pow(gam)-.4)*contrast+.4)*gain*xt.new_tensor(balance)[:,None,None]
    assert not (yt*nt).any() and not ((yt+nt)*(1-valid)).any()
    audit=dict(degrees=round(math.degrees(ang),3),flip=flip,zoom=round(zoom,4),cx=round(cx,4),cy=round(cy,4),focus=int(target is not None and not fallback),fallback=int(fallback),gain=round(gain,5),gamma=round(gam,5),contrast=round(contrast,5),rgb=balance,before=before,after=int(yt.sum()),clear=int(nt.sum()),valid=int(valid.sum()))
    assert not before or audit['after']>0
    return xt.clamp(0,1),yt,nt,valid,audit
def health():
    records=read(here.parent/'Healthy/train.csv')
    assert len({r['id'] for r in records})==len(records)
    rng=random.Random(seed);rng.shuffle(records)
    picked=records[:132]
    assert len(picked)>0
    for r in picked:assert digest((base/r['photo']).read_bytes())==r['sha256']
    return records,picked
def lock(out,payload):
    tmp=out/'pending.json';jsonout(tmp,payload);tmp.replace(out/'locked.json')
def fit(tag,data):
    X,Y,N,records,dx,dy,db=data
    out=here/tag
    out.mkdir(exist_ok=False)
    t0=time.time();torch.manual_seed(seed)
    path=base/'09_Reviewed/Training/res512/model.safetensors'
    sha=digest(path.read_bytes())
    assert sha=='d5a9ea6de129ed2dd49ee693f14c9cdab7d0ee26bfa0a92813763df9ef3f8014'
    enc,h=readmodel(path)
    if tag=='A':
        v=validate(enc,h,dx,dy,db)
        assert abs(v['iou']-.5283755024828565)<1e-6
        shutil.copyfile(path,out/'model.safetensors')
        assert digest((out/'model.safetensors').read_bytes())==sha
        lock(out,dict(**v,side=512,hash=sha,initial='09_Reviewed/res512',updates=0))
        print('A baseline verified',v,flush=True);return
    allhealthy,selected=health() if tag=='E' else ([],[])
    if selected:
        assert not {r['sha256'] for r in selected}&{r['sha'] for r in records}
        savecsv(out/'healthy.csv',selected)
    enc.requires_grad_(True).eval()
    initial={k:v.detach().clone() for k,v in enc.named_parameters()}
    opt=torch.optim.AdamW([dict(params=h.parameters(),lr=2e-5),dict(params=enc.parameters(),lr=2e-6)],weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=33,eta_min=2e-7)
    jsonout(out/'settings.json',dict(seed=seed,side=512,arm=tag,epochs=1,batches=33,initial_sha256=sha,
      initial='09_Reviewed/Training/res512',threshold=.90,lr=[2e-5,2e-6],negative_weight=.25,healthy_available=len(allhealthy),
      healthy_used=len(selected),healthy_unused=len(allhealthy)-len(selected),approved_sha=digest((base/'10_Round2/approved.csv').read_bytes())))
    savecsv(out/'training.csv',records)
    losses=[];log=[];stats=[]
    print('Starting',tag,flush=True)
    for step,(ep,idx,sizes) in enumerate(ref.schedule(records),1):
        if ep>1:break
        h.train();torch.manual_seed(seed+step)
        xyz=[]
        for j in idx:
            a,b,c,d,info=sample(X[j].float()/255,Y[j].float(),N[j].float(),j,tag,records[j]['kind'])
            xyz.append((a,b,c,d));log.append(dict(step=step,id=records[j]['id'],kind=records[j]['kind'],**info))
        x,y,n,v=[torch.stack(z) for z in zip(*xyz)]
        opt.zero_grad(set_to_none=True)
        z=h(maps(enc,x))
        a,b,c=z.split(sizes);mark,other,pos=y.split(sizes);valid=v[:sizes[0]]
        prob=a.sigmoid()*valid
        loss=(valid*F.binary_cross_entropy_with_logits(a,mark,pos_weight=z.new_tensor(3.),reduction='none')).sum()/valid.sum()
        loss=loss+1-((2*(prob*mark).sum((1,2,3))+1)/((prob+mark).sum((1,2,3))+1)).mean()
        loss=loss+.15*(F.softplus(b)*other).sum()/other.sum().clamp_min(1)
        neg=n[-sizes[-1]:];w=z.new_tensor([records[k]['weight'] for k in idx[-sizes[-1]:]])
        def masked(signal,targets):return (targets*signal).sum((1,2,3))/targets.sum((1,2,3)).clamp_min(1)
        loss=loss+.025*((masked(F.softplus(-c),pos)+1.25*masked(F.softplus(c),neg))*w).mean()
        loss.backward()
        neg_loss=0.
        if selected:
            extras=[];valids=[]
            for j in range(step-1,len(selected),33):
                r=selected[j]
                photo=raw(Image.open(base/r['photo']).convert('RGB'),512).float()/255
                blank=torch.zeros_like(photo[:1])
                xt,_,_,vt,info=sample(photo,blank,blank,1000+j,tag,'Healthy')
                extras.append(xt);valids.append(vt)
                log.append(dict(step=step,id=r['id'],kind='Healthy',**info))
            if extras:
                mask=torch.stack(valids)
                hz=h(maps(enc,torch.stack(extras)))
                # Hardest 1% of valid logits retain gradient even for sparse false positives.
                errors=F.softplus(hz)*mask
                hl=.25*errors.flatten(1).topk(2621,dim=1).values.mean()
                hl.backward();neg_loss=hl.item()
        if step==1:assert all(p.grad is not None for p in enc.parameters())
        nn.utils.clip_grad_norm_(list(enc.parameters())+list(h.parameters()),5,error_if_nonfinite=True)
        opt.step();sched.step()
        losses.append(loss.item()+neg_loss)
        stats.append(dict(step=step,base=loss.item(),healthy=neg_loss,seconds=round(time.time()-t0,2)))
        if step%10==0 or step==33:
            savecsv(out/'exposures.csv',log);savecsv(out/'steps.csv',stats)
            print(tag,step,stats[-1],flush=True)
    assert len({r['id'] for r in log})==len(log)==259+len(selected)
    dev=validate(enc,h,dx,dy,db)
    ckpt(out/'model.safetensors',enc,h,.90)
    ee,hh=readmodel(out/'model.safetensors')
    v=validate(ee,hh,dx,dy,db)
    assert abs(v['score']-dev['score'])<1e-7
    changes=[abs(ee.encoder.block[i][0].attention.self.query.weight-initial[f'encoder.block.{i}.0.attention.self.query.weight']).max().item() for i in range(4)]
    assert min(changes)>0
    meta=dict(**v,arm=tag,hash=digest((out/'model.safetensors').read_bytes()),side=512,encoder_stage_changes=changes,updates=33,exposures=len(log),total_seconds=round(time.time()-t0,2),loss=float(np.mean(losses)),focus=sum(r['focus'] for r in log),fallback=sum(r['fallback'] for r in log))
    lock(out,meta);print('Locked',meta,flush=True)
if __name__=='__main__':
    data=ref.dataset(512)
    for tag in sys.argv[1:]:fit(tag,data)

