"""Secondary, fixed one-pass continuation on additional verified training photos."""
from refine import *
import refine, argparse
from PIL import ImageOps
torch.set_num_threads(4)
epochs=refine.epochs=1
seed=refine.seed=2407
def expanded():
    x,y,n,rr,dx,dy,db=ref.dataset(512)
    t=np.load(cache/'train_teacher.npy',mmap_mode='r')
    records=read(here/'logs/train.csv')
    assert [r['id'] for r in rr]==[r['id'] for r in records[:259]]
    old=read(here/'logs/healthy.csv')
    assert len(old)==186
    source=here.parent/'Healthy/train_extra.csv'
    assert digest(source.read_bytes())=='ddbf2076af9632d797b420f850a144e935b54eb5256916b22747f8bf48829c97'
    extra=read(source)
    assert extra
    health=old+[dict(id=a['id'],photo=a['photo'],sha256=a['sha256'],source=a['source'],pool='extra') for a in extra]
    xx=[]
    for a in health:
        path=root/a['photo']
        assert digest(path.read_bytes())==a['sha256']
        with Image.open(path) as im:xx.append(raw(ImageOps.exif_transpose(im) if a['pool']=='extra' else im,512))
    records=records+[dict(id=a['id'],kind='Healthy',weight=1.,mark_pixels=0,clear_pixels=0,sha=a['sha256']) for a in extra]
    assert len(records)==len({a['id'] for a in records})==len({a['sha'] for a in records})
    assert not {a['sha'] for a in records}&{a['sha'] for a in read(cache/'dev.csv')}
    w=torch.zeros_like(y[:,0],dtype=torch.float32)
    for i,r in enumerate(rr):
        if r['kind']=='Brownspot':continue
        labs,_=label(y[i,0].numpy(),conn)
        area=np.bincount(labs.ravel())[1:]
        emph=1.+(area<512)*1.+(area<=64)*.5
        w[i]=torch.from_numpy(np.r_[0.,emph/area/emph.sum()][labs])
    print('Extra',len(extra),'total',len(records),flush=True)
    return torch.cat([x,torch.stack(xx)]),y[:,0],n[:,0],w,t,records,dx,dy,db,health
def fit(ft,data):
    x,y,n,w,t,rr,dx,dy,db,health_manifest=data
    arm='FTplus' if ft else 'controlplus'
    start=here if ft else here/'control'
    out=here/arm
    assert not (out/'locked.json').exists()
    for f in ['logs','epochs']:(out/f).mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    savecsv(out/'logs/healthy.csv',health_manifest)
    savecsv(out/'logs/train.csv',rr)
    initial_path=start/'model.safetensors'
    startsha=digest(initial_path.read_bytes())
    assert startsha==json.loads((start/'locked.json').read_text())['hash']
    enc,h=readmodel(initial_path)
    enc.eval().requires_grad_(ft);h.requires_grad_(True)
    groups=stages(enc)+[list(h.parameters())]
    initial=[[p.detach().clone() for p in g] for g in groups]
    _,baseline=dev(*readmodel(A),dx,dy,db)
    m,_=dev(enc,h,dx,dy,db,baseline)
    print(arm,'initial dev',m,flush=True)
    jsonout(out/'logs/initial.json',m)
    opt=torch.optim.AdamW([dict(params=g,lr=r) for g,r in zip(groups,rates) if g[0].requires_grad],weight_decay=.01)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:.1+.45*(1+math.cos(math.pi*k/(33*epochs))))
    trainable=[p for g in groups for p in g if p.requires_grad]
    jsonout(out/'settings.json',dict(side=512,arm=arm,epochs=epochs,stage_and_head_rates=rates if ft else [0]*4+rates[-1:],groups=[sum(p.numel() for p in g) for g in groups],trainable=sum(p.numel() for p in trainable),seed=seed,baseline_sha=sha,initial=startsha,new_data_sha=digest((here.parent/'Healthy/train_extra.csv').read_bytes()),input_manifest_sha=digest((out/'logs/train.csv').read_bytes())))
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
    if (here/'FTplus/logs/exposures.csv').exists() and (here/'controlplus/logs/exposures.csv').exists():
        assert (here/'FTplus/logs/exposures.csv').read_bytes()==(here/'controlplus/logs/exposures.csv').read_bytes()
    lock=dict(**selected,arm=arm,side=512,initial=startsha,epochs=epochs,trained_steps=epochs*33,chosen_steps=selected['epoch']*33,distinct=len(rr),total_exposures=len(log),encoder_stage_changes=changes[:-1],head_change=changes[-1],changed_tensors=counts,total_seconds=round(time.time()-tic,1))
    tmp=out/'pending.json';jsonout(tmp,lock);tmp.replace(out/'locked.json')
    print('LOCKED',lock,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm',choices=['FTplus','controlplus'])
    args=p.parse_args()
    assert not (here/args.arm/'locked.json').exists()
    fit(args.arm=='FTplus',expanded())

