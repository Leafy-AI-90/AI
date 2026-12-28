"""Train-only negative mining and matched uniform control."""
from fit_cache import *
import random,shutil
E=8
seed=123
R=read(cache/'train.csv')
T=load('train_teacher')
Y=load('targets')
N=load('clear')
X=[load('train'+str(i)) for i in range(5)]
D=[load('dev'+str(i)) for i in range(5)]
dev_y=torch.tensor(load('dev_y'))
dev_b=torch.tensor([r['kind']=='Blast' for r in read(cache/'dev.csv')])
conn=np.ones((3,3),bool)
def project(p):
    return F.interpolate(torch.tensor(p)[:,None],128,mode='bilinear',align_corners=False)
def alert(m):
    return np.bincount(label(m,conn)[0].ravel())[1:].max(initial=0)>=8
def targets(p):
    hits=set();flags=set()
    for i in np.where(dev_b.numpy())[0]:
        y=label(dev_y[i,0].numpy(),conn)[0]
        m=p[i,0].numpy()>=.9
        hits.update((int(i),int(j)) for j in np.unique(y[m]) if j)
        if alert(m):flags.add(int(i))
    return hits,flags
prior=project(load('dev_teacher'))
regions,photos=targets(prior)
def evaluate(p):
    m=ref.metrics(p,dev_y,dev_b,.90)
    u,v=targets(p)
    m.update(lost_regions=len(regions-u),prior_regions=len(regions),lost_alerts=len(photos-v),prior_alerts=len(photos))
    m['score']-=.1*len(regions-u)/max(1,len(regions))+.1*len(photos-v)/max(1,len(photos))
    return m
@torch.no_grad()
def pred(h,x):
    h.eval()
    return torch.cat([h([torch.tensor(a[i:i+8]) for a in x]).sigmoid()[:,0] for i in range(0,len(x[0]),8)]).numpy()
def schedule():
    rng=random.Random(seed)
    for ep in range(1,E+1):
        g=[[j for j,r in enumerate(R) if r['kind']==k] for k in ['Blast','Brownspot','approved','Healthy']]
        for a in g:rng.shuffle(a)
        order=list(range(33));rng.shuffle(order)
        for k in order:
            sizes=(2+(k<5),3-(k<6),3-(6<=k<10),4)
            yield ep,[a.pop() for a,n in zip(g,sizes) for _ in range(n)],sizes
        assert not any(g)
def components():
    w=store('balance',Y.shape)
    counts=[]
    for j,r in enumerate(R):
        if r['kind'] not in ['Blast','approved']:continue
        lab,n=label(Y[j],conn)
        sizes=np.bincount(lab.ravel())
        assert n and sizes[1:].sum()==int(r['mark_pixels'])
        w[j]=np.r_[0.,1/(n*sizes[1:])][lab]
        counts.append(dict(id=r['id'],components=n,min_area=int(sizes[1:].min()),max_area=int(sizes[1:].max()),area_le_64=int((sizes[1:]<=64).sum())))
    w.flush()
    savecsv(here/'logs/components.csv',counts)
    return w
def mean(z,m):
    return (z*m).sum((-2,-1))/m.sum((-2,-1)).clamp_min(1)
def positive(z,y,t,w):
    balanced=(F.softplus(-z)*w).sum((-2,-1))
    keep=mean((t-z.sigmoid()).relu().square(),(t>=.9)*y)
    return balanced,keep
def negatives(z,mask,t,do_hard,ids,log,ep):
    # Rank trusted negative pixels within each image. Same coefficient on uniform arm.
    uniform=mean(F.softplus(z),mask)
    if not do_hard:return uniform,uniform
    priority=(.5*t+.5*z.detach().sigmoid()).masked_fill(~mask.bool(),-1).flatten(1)
    val,idx=priority.topk(2621,dim=1)
    sel=F.softplus(z.flatten(1).gather(1,idx))
    num=(mask.sum((-2,-1))*.01).round().long().clamp(1,2621)
    take=torch.arange(2621)[None,:]<num[:,None]
    assert (val[take]>=0).all()
    hard=(sel*take).sum(1)/num
    for i,j in enumerate(ids):
        log.append(dict(epoch=ep,id=R[j]['id'],kind=R[j]['kind'],pixel_count=num[i].item(),priority=val[i,0].item(),
                        selected_loss=hard[i].item(),uniform_loss=uniform[i].item(),peak_y=idx[i,0].item()//512,peak_x=idx[i,0].item()%512))
    return uniform,hard
def fit(hard,balance):
    name='HN' if hard else 'control'
    out=here if hard else here/'control'
    for p in ['epochs','logs']:(out/p).mkdir(exist_ok=True,parents=True)
    assert not (out/'locked.json').exists()
    torch.manual_seed(seed)
    enc,h=readmodel(weights)
    enc.eval().requires_grad_(False);h.requires_grad_(True)
    initial={k:v.detach().clone() for k,v in h.named_parameters()}
    opt=torch.optim.AdamW(h.parameters(),lr=3e-5,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=33*E,eta_min=2e-6)
    history=[];used=[];losses=[];mined=[];tic=time.time()
    for step,(ep,ix,sizes) in enumerate(schedule(),1):
        h.train()
        opt.zero_grad(set_to_none=True)
        z=h([torch.from_numpy(a[ix]) for a in X])[:,0]
        a,b,c,d=z.split(sizes)
        ya,yb,yc,yd=torch.from_numpy(Y[ix]).float().split(sizes)
        ta,tb,tc,td=torch.from_numpy(T[ix]).split(sizes)
        ja,jb,jc,jd=np.split(np.array(ix),np.cumsum(sizes)[:-1])
        wa=torch.from_numpy(balance[ja]);wc=torch.from_numpy(balance[jc])
        neg=torch.from_numpy(N[jc]).float()
        w=z.new_tensor([float(R[j]['weight']) for j in jc])
        prob=a.sigmoid()
        dense=F.binary_cross_entropy_with_logits(a,ya,pos_weight=z.new_tensor(3.))+1-((2*(prob*ya).sum((1,2))+1)/((prob+ya).sum((1,2))+1)).mean()
        ba,ka=positive(a,ya,ta,wa)
        bc,kc=positive(c,yc,tc,wc)
        partial=(w*(.5*mean(F.softplus(-c),yc)+.5*bc+1.25*mean(F.softplus(c),neg))).mean()
        brown,btop=negatives(b,yb,tb,hard,jb,mined,ep)
        healthy,htop=negatives(d,torch.ones_like(yd),td,hard,jd,mined,ep)
        keep=(ka.mean()+(w*kc).mean())*.5
        loss=dense+.025*ba.mean()+.035*partial+.75*keep+.12*brown.mean()+.03*btop.mean()+.02*healthy.mean()+.045*htop.mean()
        loss.backward()
        if step==1:assert all(p.grad is not None for p in h.parameters())
        nn.utils.clip_grad_norm_(h.parameters(),5,error_if_nonfinite=True)
        opt.step();sched.step()
        losses.append([x.item() for x in [loss,dense,partial,keep,btop.mean(),htop.mean()]])
        used.extend(dict(epoch=ep,step=step,id=R[j]['id']) for j in ix)
        if step in [1,10]:print(name,step,round(time.time()-tic,2),flush=True)
        if step%33:continue
        assert len({r['id'] for r in used[-391:]})==391
        m=evaluate(project(pred(h,D)))
        snap=out/'epochs'/f'epoch_{ep:02d}.safetensors'
        ckpt(snap,enc,h,.90)
        losses=dict(zip(['loss','dense','partial','retention','brown_term','healthy_term'],np.mean(losses,axis=0).tolist()))
        row=dict(epoch=ep,**m,**losses,hash=digest(snap.read_bytes()),seconds=round(time.time()-tic,2))
        history.append(row);losses=[]
        savecsv(out/'logs/history.csv',history);savecsv(out/'logs/exposures.csv',used)
        if hard:savecsv(out/'logs/mining.csv',mined)
        print(name,ep,m,row['seconds'],flush=True)
    chosen=max(history,key=lambda r:r['score'])
    path=out/'model.safetensors'
    shutil.copyfile(out/'epochs'/f"epoch_{chosen['epoch']:02d}.safetensors",path)
    assert digest(path.read_bytes())==chosen['hash']
    e2,h2=readmodel(path)
    assert all(torch.equal(v,e2.state_dict()[k]) for k,v in enc.state_dict().items())
    change={k:(v-initial[k]).abs().max().item() for k,v in h2.named_parameters()}
    assert max(change.values())>0
    p=pred(h2,D)
    assert abs(evaluate(project(p))['score']-chosen['score'])<1e-7
    tag='student' if hard else 'control'
    np.save(cache/('dev_'+tag+'.npy'),p)
    lock=dict(**chosen,arm=name,side=512,initial=sha,epochs_trained=E,distinct=391,steps=264,encoder_frozen=True,
              trained_parameters=sum(p.numel() for p in h.parameters()),deltas=change,train_seconds=round(time.time()-tic,2))
    jsonout(out/'locked.json',lock)
    print('Locked',name,chosen,flush=True)
    q=pred(h2,X)
    np.save(cache/('train_'+tag+'.npy'),q)
    rows=[dict(id=r['id'],kind=r['kind'],teacher=int(alert(a>=.9)),selected=int(alert(b>=.9))) for r,a,b in zip(R,project(T)[:,0].numpy(),project(q)[:,0].numpy())]
    savecsv(out/'logs/train_alerts.csv',rows)
    print('Train maps complete',name,round(time.time()-tic,2),flush=True)
if __name__=='__main__':
    (here/'logs').mkdir(exist_ok=True)
    assert all(json.loads((cache/(g+'_ready.json')).read_text())['encoder_sha']==sha for g in ['dev','train'])
    start=evaluate(prior)
    assert abs(start['iou']-.5283755024828565)<1e-6
    print('A',start,flush=True)
    jsonout(here/'logs/initial_dev.json',start)
    w=components()
    fit(True,w)
    fit(False,w)

