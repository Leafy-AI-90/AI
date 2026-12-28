"""Train on verified 128-grid proposals with original supervised positive replay."""
from edge_model import *
import time
from collections import Counter
from safetensors.torch import save_file
from torch.nn.functional import binary_cross_entropy_with_logits as bce
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.manual_seed(2402)
def items():
    orig=json.loads((HERE/'locked.json').read_text())
    for file in ('../Split/train.csv','../Split/eval.csv','../Decisions/regions.csv'):
        assert sha(HERE/file)==orig['sha256'][file]
    verified={r['region_id'] for r in read(ROOT/'Decisions/regions.csv') if r['decision']=='approve_fp'}
    fit={r['id'] for r in read(ROOT/'Split/eval.csv') if r['role']=='train'}
    for r,rgb,m in negative():
        assert r['region_id'] in verified and r['image_id'] in fit
        yield r['image_id'],r['region_id'],'approve_fp',0,rgb,m
    cache=OUT/'13_Hard_Negatives/Training/cache'
    rows=read(cache/'train.csv')
    x,y,a=[np.load(cache/(t+'.npy'),mmap_mode='r') for t in ('train0','targets','train_teacher')]
    for item in read(OUT/'17_Multiscale/Training/logs/roster.csv'):
        if item['role']!='fit' or item['kind'] not in ('Blast','approved'): continue
        j=int(item['index'])
        uid=item['id']
        assert rows[j]['id']==uid and rows[j]['sha']==item['sha']
        rgb=x[j].reshape(3,2,2,128,128).transpose(3,1,4,2,0).reshape(256,256,3)
        rgb=(np.rint((rgb*[.229,.224,.225]+[.485,.456,.406])*1020)/4).astype('float32')
        ref=y[j].astype(bool)
        with np.load(OUT/f'17_Multiscale/Training/cache/{j:03}.npz') as z:
            assert np.array_equal(ref,z['target']) and np.array_equal(a[j],z['teacher'])
        p=a[j].reshape(128,4,128,4)[:,1:3,:,1:3].mean((1,3))
        projected=ref.reshape(128,4,128,4).max((1,3))
        covered=np.zeros_like(projected)
        for i,m in enumerate(proposals(p>=.90),1):
            if (m&projected).sum()>=.25*m.sum():
                yield uid,'P'+str(i),'proposal',1,rgb,expand(m)
                covered|=m
        lab,n=ndi.label(ref,CONN)
        for k in range(1,n+1):
            ys,xs=np.nonzero(lab==k)
            m=np.zeros((128,128),bool)
            m[ys//4,xs//4]=True
            if len(ys)>=512 and (m&covered).any(): continue
            band='tiny' if len(ys)<=64 else 'small' if len(ys)<512 else 'other'
            yield uid,'L'+str(k),band,1,rgb,expand(m)
def fit():
    start=time.monotonic()
    assert not (EDGE/'model.safetensors').exists()
    ledger=[]
    xx=[]
    for uid,rid,kind,t,rgb,m in items():
        q,v=vector(rgb,m)
        ledger.append(dict(id=uid,region_id=rid,kind=kind,target=t,margin=int(margin(q)),**q))
        xx.append(v)
    print(Counter(v['kind'] for v in ledger))
    x=torch.from_numpy(np.stack(xx))
    y=torch.tensor([v['target'] for v in ledger],dtype=torch.float32)
    count=Counter(v['id'] for v in ledger)
    pos=[v for v in ledger if v['target']]
    assert len({r['id'] for r in pos})==164
    weight=torch.tensor([dict(proposal=3.,tiny=2.).get(v['kind'],1.)/count[v['id']]**.5 for v in ledger])
    for k in [0,1]:weight[y==k]*=(k+1)/(3*weight[y==k].sum())
    mu=(x*weight[:,None]).sum(0)
    sd=(((x-mu)**2*weight[:,None]).sum(0)).sqrt().clamp_min(.01)
    z=((x-mu)/sd).clamp(-3,3)
    w=torch.zeros(x.shape[1],requires_grad=True)
    b=torch.zeros(1,requires_grad=True)
    opt=torch.optim.Adam([w,b],lr=.04)
    logs=[]
    for ep in range(1,121):
        opt.zero_grad()
        loss=(bce(z@w+b,y,reduction='none')*weight).sum()+.025*w.square().sum()
        loss.backward()
        opt.step()
        logs.append(dict(epoch=ep,loss_before=float(loss.detach()),weight_norm=float(w.detach().norm())))
    state={'mu':mu,'sd':sd,'w':w.detach(),'bias':b.detach()}
    vals=scores(state,x)
    assert torch.isfinite(vals).all() and logs[-1]['loss_before']<logs[0]['loss_before']
    for r,p,v in zip(ledger,vals.tolist(),weight.tolist()):r.update(score=p,weight=v)
    # Require a margin below the smallest positive score eligible by appearance.
    threshold=max(0.,min([.35]+[v['score']-.025 for v in pos if v['margin']]))
    maps=OUT/'17_Multiscale/Maps'
    ids=json.loads((maps/'A_screen.json').read_text())['ids']
    assert ids==json.loads((maps/'context_screen.json').read_text())['ids']
    aa,cc=[np.load(maps/(t+'_screen.npy'),mmap_mode='r') for t in ('A','context')]
    cal=[]
    for uid in sorted({r['id'] for r in ledger if not r['target']}):
        j=ids.index(uid)
        block=[v for v in ledger if v['id']==uid]
        core=int((aa[j]>=.9).sum())
        ctx=float(cc[j].max())
        ok=core<=2048 and ctx<.97 and all(v['margin'] for v in block)
        high=max(v['score'] for v in block)
        cal.append(dict(id=uid,core=core,context=ctx,eligible=int(ok),score=high,cleared=int(ok and high<threshold)))
    save(EDGE/'calibration.csv',cal)
    save(EDGE/'history.csv',logs)
    save(EDGE/'replay.csv',ledger)
    save_file(state,str(EDGE/'model.safetensors'))
    assert torch.equal(scores(load_file(str(EDGE/'model.safetensors')),x),vals)
    files=('train_edge.py','edge_model.py','margin24.py','model.safetensors','replay.csv','history.csv','calibration.csv','../Training/verifier.py','../Training/score.py','../Split/train.csv','../Split/eval.csv')
    lock=dict(threshold=threshold,epochs=120,lr=.04,optimizer='Adam',parameters=11,negatives=46,positives=len(pos),eligible_positive=sum(v['margin'] for v in pos),fit_cleared=sum(v['cleared'] for v in cal),counts=Counter(v['kind'] for v in ledger),seconds=time.monotonic()-start,sha256={p:sha(EDGE/p) for p in files})
    (EDGE/'locked.json').write_text(json.dumps(lock,indent=2))
    print(lock)
if __name__=='__main__':fit()
