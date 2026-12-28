"""Boundary-supervised Pyramid training. Fit photos and dev selection only."""
from prepare import *
from scipy.ndimage import binary_erosion,binary_dilation
from scipy.optimize import linear_sum_assignment
import random,math,shutil
seed=1517
epochs=6
rates=(6e-5,3e-6)
conn=np.ones((3,3),bool)
rows=read(logs/'train.csv')
Y=load('targets');N=load('clear')
assert len(rows)==477
def extra(name):return np.load(cache15/('extra'+name+'.npy'),mmap_mode='r')
assert json.loads((cache15/'extra_ready.json').read_text())['encoder_sha']==sha
X=[(load('train'+str(i)),extra(str(i))) for i in range(5)]
T=load('train_teacher'),extra('_teacher')
D=[load('dev'+str(i)) for i in range(5)]
def batch(a,i):
    # Indexing preserves the order of the shuffled batch across both cache files.
    u,v=a
    p=np.empty((len(i),*u.shape[1:]),dtype=np.float32)
    for k,j in enumerate(i):p[k]=u[j] if j<391 else v[j-391]
    return torch.from_numpy(p)
def schedule():
    gen=random.Random(seed)
    for ep in range(1,epochs+1):
        groups=[[j for j,r in enumerate(rows) if r['kind']==k] for k in ['Blast','Brownspot','approved','Healthy']]
        for g in groups:gen.shuffle(g)
        order=list(range(33));gen.shuffle(order)
        for k in order:
            sizes=(2+(k<5),3-(k<6),3-(6<=k<10),6+(k<20))
            yield ep,[g.pop() for g,m in zip(groups,sizes) for _ in range(m)],sizes
        assert not any(groups)
def supervision():
    # Components carry comparable mass regardless of area. Edges use fully labelled images only.
    w=np.zeros((259,512,512),np.float32)
    masks=np.zeros((259,3,512,512),np.uint8)
    log=[]
    for j,r in enumerate(rows[:259]):
        if r['kind']=='Brownspot':continue
        y=Y[j].astype(bool);z,n=label(y,conn)
        areas=np.bincount(z.ravel())[1:]
        weight=1.+(areas<512)*.75+(areas<=64)*.25
        w[j]=np.r_[0.,weight/(weight.sum()*areas)][z]
        if r['kind']=='Blast':
            # 2 px on each side. Pixels lost by a 3x3 opening mark thin positive detail.
            er=binary_erosion(y,conn)
            masks[j,0]=y&~binary_erosion(er,conn)
            masks[j,1]=binary_dilation(y,conn,iterations=2)&~y
            masks[j,2]=y&~binary_dilation(er,conn)
        assert not (N[j]&Y[j]).any()
        assert int(y.sum())==int(r['mark_pixels'])
        log.append(dict(id=r['id'],kind=r['kind'],count=n,small=int((areas<512).sum()),tiny=int((areas<=64).sum()),
            foreground=int(y.sum()),inside=int(masks[j,0].sum()),outside=int(masks[j,1].sum()),thin=int(masks[j,2].sum())))
    savecsv(logs/'supervision.csv',log)
    return w,masks
def development():
    d=ds();extend(d)
    rr=[r for r in d.rows if r['role']=='dev']
    assert [r['sha'] for r in rr]==[r['sha'] for r in read(cache/'dev.csv')]
    return np.stack([msk(d.pair(r)[1],512)[0].numpy() for r in rr]),np.array([r['label']=='Blast' for r in rr])
def summary(probs,Yd,blast,prior=None):
    # Pixel, boundary and one-to-one component metrics on the native grid.
    true_positives=union=bp=bt=pc=tc=overlap=marked=small=0
    hits=set();flags=set();splits=0
    projected=F.interpolate(torch.tensor(probs)[:,None],128,mode='bilinear',align_corners=False)[:,0].numpy()
    for i,(p,y) in enumerate(zip(probs>=.9,Yd)):
        if not blast[i]:
            overlap+=int((p&y).sum());marked+=int(y.sum());continue
        true_positives+=int((p&y).sum());union+=int((p|y).sum())
        s=p&~binary_erosion(p,conn);t=y&~binary_erosion(y,conn)
        bp+=int((s&binary_dilation(t,conn,iterations=2)).sum());pc+=int(s.sum())
        bt+=int((t&binary_dilation(s,conn,iterations=2)).sum());tc+=int(t.sum())
        g,k=label(y,conn);h,n=label(p,conn)
        tab=np.bincount((g*(n+1)+h).ravel(),minlength=(k+1)*(n+1)).reshape(k+1,n+1)
        area=tab.sum(1)[1:];inter=tab[1:,1:]
        small+=int((area<512).sum())
        splits+=int(np.maximum((inter>0).sum(1)-1,0).sum())
        q=inter/np.maximum(area[:,None]+tab.sum(0)[None,1:]-inter,1)
        a,b=linear_sum_assignment(q,maximize=True)
        hits.update((i,j) for j in a[(q[a,b]>=.50)&(area[a]<512)])
        if np.bincount(label(projected[i]>=.9,conn)[0].ravel())[1:].max(initial=0)>=8:flags.add(i)
    iou=true_positives/max(1,union);brown=overlap/max(1,marked)
    prec=bp/max(pc,1);rec=bt/max(tc,1);bf=2*prec*rec/max(1e-8,prec+rec)
    prior_hits,prior_flags=(hits,flags) if prior is None else prior
    lost=len(prior_hits-hits);dropped=len(prior_flags-flags)
    score=.50*bf+.30*iou+.20*len(hits)/max(1,small)-.25*brown-.15*lost/max(1,len(prior_hits))-.2*dropped/max(1,len(prior_flags))-.001*splits
    return dict(boundary_f1=bf,iou=iou,brown=brown,small=len(hits),total_small=small,lost_small=lost,alerts=len(flags),lost_alerts=dropped,split_excess=splits,score=score),(hits,flags)
@torch.inference_mode()
def dev_pred(h):
    h.eval()
    return torch.cat([h([torch.tensor(v[i:i+6]) for v in D]).sigmoid()[:,0] for i in range(0,len(D[0]),6)]).numpy()
def div(x,y):return (x*y).sum((-2,-1))/y.sum((-2,-1)).clamp_min(1)
def keep(z,y,t):return div((t-z.sigmoid()).relu().square(),(t>=.9)*y)
def loss(z,ix,sizes,t,w,masks):
    nb,no,na,nh=sizes
    a,b,c,d=z.split(sizes)
    ja,jb,jc,jd=np.split(np.asarray(ix),np.cumsum(sizes)[:-1])
    ya,yb,yc=torch.from_numpy(Y[ix[:-nh]]).float().split((nb,no,na))
    ta,tb,tc,td=t.split(sizes)
    p=a.sigmoid()
    dense=F.binary_cross_entropy_with_logits(a,ya,pos_weight=z.new_tensor(3.))+1-((2*(p*ya).sum((1,2))+1)/((p+ya).sum((1,2))+1)).mean()
    inner,outer,thin=torch.from_numpy(masks[ja]).float().unbind(1)
    # Shift logits so the equal-error point of this local term equals the fixed operating threshold.
    u=a-math.log(9.)
    edge=(div(F.softplus(-u),inner)+div(F.softplus(u),outer)).mean()*.5
    detail=div(F.softplus(-u),thin).mean()
    balanced=(F.softplus(-a)*torch.from_numpy(w[ja])).sum((1,2)).mean()
    partial=(F.softplus(-c)*torch.from_numpy(w[jc])).sum((1,2))
    weight=z.new_tensor([float(rows[j]['weight']) for j in jc])
    partial=(weight*(.6*partial+.4*div(F.softplus(-c),yc)+1.25*div(F.softplus(c),torch.from_numpy(N[jc]).float()))).mean()
    protect=(keep(a,ya,ta).mean()+(weight*keep(c,yc,tc)).mean())*.5
    brown=div(F.softplus(b),yb).mean()
    # Within-photo online hard mining. Use both frozen A and current model.
    rank=(td+d.detach().sigmoid()).flatten(1).topk(2621,dim=1).indices
    hard=F.softplus(d.flatten(1).gather(1,rank)).mean(1)
    healthy=.05*F.softplus(d).mean()+.018*hard.mean()
    total=dense+.12*edge+.018*detail+.032*balanced+.042*partial+1.5*protect+.15*brown+healthy
    return total,[total,edge,detail,partial,protect,hard.mean()],hard.detach().tolist()
def fit():
    tic=time.time()
    assert not (here/'locked.json').exists()
    snapshots=here/'epochs';snapshots.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    enc,h=readmodel(weights)
    enc.requires_grad_(False).eval();h.requires_grad_(True)
    initial={name:p.detach().clone() for name,p in h.named_parameters()}
    w,mask=supervision()
    y,b=development()
    p=dev_pred(h)
    assert np.array_equal(p>=.90,load('dev_teacher')>=.90)
    m,prior=summary(p,y,b)
    jsonout(logs/'initial.json',m)
    print('Teacher',m,flush=True)
    opt=torch.optim.AdamW(h.parameters(),lr=rates[0],weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs*33,eta_min=rates[1])
    jsonout(here/'settings.json',dict(seed=seed,epochs=epochs,side=512,initial=sha,trainable=sum(p.numel() for p in h.parameters()),
            encoder_frozen=True,train_manifest=digest((logs/'train.csv').read_bytes()),rates=rates,threshold=.9))
    history=[];exposed=[];losses=[];mined=[]
    for step,(ep,ix,sizes) in enumerate(schedule(),1):
        h.train();opt.zero_grad(set_to_none=True)
        z=h([batch(x,ix) for x in X])[:,0]
        v,terms,hard=loss(z,ix,sizes,batch(T,ix),w,mask)
        v.backward()
        if step==1:assert all(p.grad is not None for p in h.parameters())
        nn.utils.clip_grad_norm_(h.parameters(),5,error_if_nonfinite=True)
        opt.step();sched.step()
        losses.append([x.item() for x in terms])
        exposed.extend(dict(epoch=ep,step=step,id=rows[j]['id']) for j in ix)
        mined.extend(dict(epoch=ep,step=step,id=rows[j]['id'],top_pixels=2621,hard_bce=u) for j,u in zip(ix[-sizes[-1]:],hard))
        if step in (1,10):print('Step',step,round(time.time()-tic,1),flush=True)
        if step%33:continue
        assert len({r['id'] for r in exposed[-477:]})==477
        m,_=summary(dev_pred(h),y,b,prior)
        snap=snapshots/f'epoch_{ep:02d}.safetensors'
        ckpt(snap,enc,h,.9)
        ls=dict(zip(['loss','edge','thin','partial','retention','hard_bce'],np.mean(losses,axis=0).tolist()))
        row=dict(epoch=ep,**m,**ls,hash=digest(snap.read_bytes()),seconds=round(time.time()-tic,2))
        history.append(row);losses=[]
        savecsv(logs/'history.csv',history);savecsv(logs/'exposures.csv',exposed);savecsv(logs/'mining.csv',mined)
        print('Epoch',ep,m,row['seconds'],flush=True)
    chosen=max(history,key=lambda r:r['score'])
    path=here/'model.safetensors'
    shutil.copyfile(snapshots/f"epoch_{chosen['epoch']:02d}.safetensors",path)
    assert digest(path.read_bytes())==chosen['hash']
    e2,h2=readmodel(path)
    assert all(torch.equal(v,e2.state_dict()[k]) for k,v in enc.state_dict().items())
    changes={k:float((v.detach()-initial[k]).abs().max()) for k,v in h2.named_parameters()}
    assert all(v>0 for v in changes.values())
    p=dev_pred(h2)
    assert abs(summary(p,y,b,prior)[0]['score']-chosen['score'])<1e-7
    np.save(cache15/'dev_student.npy',p)
    jsonout(logs/'changes.json',changes)
    lock=dict(**chosen,arm='B',initial=sha,side=512,threshold=.90,encoder_frozen=True,distinct=477,epochs=epochs,
            steps=epochs*33,exposures=len(exposed),selected_steps=chosen['epoch']*33,total_seconds=round(time.time()-tic,1))
    jsonout(here/'pending.json',lock);(here/'pending.json').replace(here/'locked.json')
    print('Locked',lock,flush=True)
if __name__=='__main__':fit()
