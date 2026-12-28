"""Controlled, live-gradient SegFormer B0 fine-tuning, CPU. Run from Outputs/06_Code."""
import sys,random,time,math,shutil
from net import *
from fit import choose,groups
from predict import load
from expansion import extend
root=Path(__file__).resolve().parents[1]
runs=root/'04_Models'
def ckpt(p,enc,head,threshold):
    s={'encoder.'+k:v.contiguous() for k,v in enc.state_dict().items()}
    s.update({'head.'+k:v.contiguous() for k,v in head.state_dict().items()})
    save_file(s,str(p),metadata={'threshold':str(threshold),'purpose':'visible rice leaf symptoms, RGB research only'})
def readmodel(p):
    enc=SegformerModel(SegformerConfig.from_pretrained(str(base/'backbone'),local_files_only=True))
    head=Pyramid()
    s=load_file(str(p))
    for mod,prefix in [(enc,'encoder.'),(head,'head.')]:
        mod.load_state_dict({k[len(prefix):]:v for k,v in s.items() if k.startswith(prefix)},strict=True)
    return enc.eval(),head.eval()
def fine(name,unfreeze,seed=123,epochs=10,extra=None):
    aux=.025 if name=='all95' else .10
    earliest=6 if name=='all95' else 1
    out=runs/name;out.mkdir(exist_ok=False)
    d=ds();extend(d)
    fit=[r for r in d.rows if r['role']=='fit'];dev=[r for r in d.rows if r['role']=='dev']
    assert len(fit)==164 and len(dev)==30
    savecsv(out/'training.csv',fit)
    X,Y,_=parts(d,fit)
    dx,_,dy=parts(d,dev)
    db=torch.tensor([r['label']=='Blast' for r in dev])
    enc,h,t=load('run02')
    enc.requires_grad_(unfreeze).eval() # dropout and stochastic depth disabled in both arms
    h.train()
    enc0={k:v.detach().clone() for k,v in enc.named_parameters()}
    torch.manual_seed(seed)
    rng=random.Random(seed);aug=torch.Generator().manual_seed(seed+7)
    positive=groups(fit,'Blast');compete=groups(fit,'Brownspot')
    n=16
    params=[{'params':h.parameters(),'lr':.0005}]
    if unfreeze: params.append({'params':enc.parameters(),'lr':.00004})
    opt=torch.optim.AdamW(params,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=n*epochs,eta_min=.000002)
    history=[];best=-100.;start=time.time()
    if extra: pool=extra(out,d)
    else:pool=None
    jsonout(out/'settings.json',dict(partial_weight=aux if extra else 0,first_eligible_epoch=earliest,seed=seed,epochs=epochs,batches=n,encoder_trainable=unfreeze,learning_rates=[g['lr'] for g in opt.param_groups],trainable_encoder_params=sum(p.numel() for p in enc.parameters() if p.requires_grad),trainable_head_params=sum(p.numel() for p in h.parameters()),initial='run02',selection='max pooled development IoU - 0.5 x brown overlap',extra=0 if pool is None else len(pool[0])))
    extra_aug=torch.Generator().manual_seed(seed+91)
    def pick(g):
        while True:
            order=g.copy();rng.shuffle(order)
            for a in order:yield rng.choice(a)
    pos,neg=pick(positive),pick(compete)
    for epoch in range(1,epochs+1):
        h.train();losses=[]
        for step in range(n):
            ids=[next(pos) for _ in range(4)]+[next(neg) for _ in range(4)]
            x=X[ids];target=Y[ids]
            if pool is not None:
                ix=[((epoch-1)*n+step)%len(pool[0])]
                x=torch.cat((x,pool[0][ix]))
            rot=int(torch.randint(4,(1,),generator=aug))
            flip=bool(torch.rand((),generator=aug)<.5)
            def geom(a):
                a=torch.rot90(a,rot,(-2,-1))
                return a.flip(3) if flip else a
            x=geom(x);target=geom(target)
            color=.93+.14*torch.rand((8,3,1,1),generator=aug)
            lum=.83+.34*torch.rand((8,1,1,1),generator=aug)
            if pool is not None:
                color=torch.cat((color,.93+.14*torch.rand((1,3,1,1),generator=extra_aug)))
                lum=torch.cat((lum,.83+.34*torch.rand((1,1,1,1),generator=extra_aug)))
            x=((x-.4)*lum+.4)*color
            opt.zero_grad(set_to_none=True)
            z=h(maps(enc,x.clamp(0,1)))
            y=target[:4];p=z[:4].sigmoid()
            dice=1-((2*(p*y).sum((1,2,3))+1)/((p+y).sum((1,2,3))+1)).mean()
            loss=F.binary_cross_entropy_with_logits(z[:4],y,pos_weight=z.new_tensor(3.))+dice
            loss=loss+.12*(F.softplus(z[4:8])*target[4:]).sum()/target[4:].sum().clamp_min(1)
            if pool is not None:
                # Extra partial supervision is confined to explicitly labelled pixels.
                truth=geom(pool[1][ix]);valid=geom(pool[2][ix])
                a=valid*truth;b=valid*(1-truth)
                loss=loss+aux*((a*F.softplus(-z[8:])).sum()/a.sum().clamp_min(1)+(b*F.softplus(z[8:])).sum()/b.sum().clamp_min(1))
            loss.backward()
            if unfreeze and step==0:
                assert all(p.grad is not None for p in enc.parameters())
            nn.utils.clip_grad_norm_(list(enc.parameters())+list(h.parameters()),5,error_if_nonfinite=True)
            opt.step();scheduler.step()
            losses.append(loss.item())
        with torch.no_grad():
            q=probs(h.eval(),cache(enc,dx))
            m=choose(q,dy,db)
            delta=sum(float((v-enc0[k]).square().sum()) for k,v in enc.named_parameters())**.5
            assert (delta>0)==unfreeze
            item=dict(epoch=epoch,loss=float(np.mean(losses)),**m,encoder_delta_l2=delta,seconds=round(time.time()-start,2))
            history.append(item)
            if epoch>=earliest and m['score']>best:
                best=m['score'];chosen=item
                ckpt(out/'model.safetensors',enc,h,m['threshold'])
            savecsv(out/'history.csv',history)
            print(name,epoch,'dev',round(m['iou'],4),'score',round(m['score'],4),item['seconds'],flush=True)
    ee,hh=readmodel(out/'model.safetensors')
    with torch.no_grad():
        v=choose(probs(hh,cache(ee,dx)),dy,db)
        assert abs(v['score']-chosen['score'])<1e-7
        changes=[abs(ee.encoder.block[i][0].attention.self.query.weight-enc0[f'encoder.block.{i}.0.attention.self.query.weight']).max().item() for i in range(4)]
        assert all((c>0)==unfreeze for c in changes)
    jsonout(out/'locked.json',dict(**chosen,encoder_stage_query_max_abs_changes=changes,hash=digest((out/'model.safetensors').read_bytes())))
if __name__=='__main__':
    for tag in sys.argv[1:]:
        if tag in ('with_annotations','all95'):
            from inject import build
            fine(tag,True,extra=build)
        else:
            assert tag in ('encoder','head_only')
            fine(tag,tag=='encoder')

