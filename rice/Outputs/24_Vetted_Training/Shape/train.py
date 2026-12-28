"""Trains a verifier only. No evaluation predictions or thresholds enter optimization."""
import time
from collections import Counter
from PIL import ImageOps
from safetensors.torch import save_file
from verifier import *
from torch.nn.functional import binary_cross_entropy_with_logits as bce
CACHE=OUT/'13_Hard_Negatives/Training/cache'
ROSTER=OUT/'17_Multiscale/Training/logs/roster.csv'
EPOCHS=120
torch.set_num_threads(1)
torch.manual_seed(2401)
torch.use_deterministic_algorithms(True)

def samples():
    fit=read(ROOT/'Split/train.csv')
    decisions={r['region_id']:r for r in read(ROOT/'Decisions/regions.csv')}
    groups=read(ROOT/'Split/eval.csv')
    ids={r['image_id'] for r in fit}
    keep={r['id'] for r in groups if r['role']=='train'}
    assert ids==keep and ids and len(ids)<108
    assert not ids.intersection({r['id'] for r in groups if r['role']!='train'})
    assert len(fit)==len({r['region_id'] for r in fit})
    assert {r['region_id'] for r in fit}=={r['region_id'] for r in decisions.values() if r['image_id'] in ids}
    for r in fit:
        q=decisions[r['region_id']]
        assert q['decision']=='approve_fp' and all(r[k]==q[k] for k in ('image_id','image_sha256','mask_sha256','area'))
        d=OUT/'22_FP_Review'
        assert sha(d/r['image'])==r['image_sha256'] and sha(d/r['mask'])==r['mask_sha256']
        with Image.open(d/r['image']) as raw:
            rgb=rgb256(ImageOps.exif_transpose(raw).convert('RGB'))
        m=np.asarray(Image.open(d/r['mask']).convert('L'))>127
        assert m.shape==(128,128) and m.sum()==int(q['area']) and len(proposals(m))==1
        yield r['image_id'],r['region_id'],'approve_fp',0,int(m.sum())*16,features(rgb,expand(m))
    # Exact 2x2 RGB sums and original 512 targets in the frozen training cache.
    rows=read(CACHE/'train.csv')
    x=np.load(CACHE/'train0.npy',mmap_mode='r')
    y=np.load(CACHE/'targets.npy',mmap_mode='r')
    assert len(rows)==len(x)==len(y)==391
    for item in read(ROSTER):
        if item['role']!='fit' or item['kind'] not in ('Blast','approved'): continue
        j=int(item['index'])
        r=rows[j]
        assert item['id']==r['id'] and item['sha']==r['sha'] and r['id'] not in ids
        pooled=x[j].reshape(3,2,2,128,128).transpose(3,1,4,2,0).reshape(256,256,3)
        rgb=(np.rint((pooled*[.229,.224,.225]+[.485,.456,.406])*1020)/4).astype('float32')
        ref=y[j].astype(bool)
        with np.load(OUT/f'17_Multiscale/Training/cache/{j:03}.npz') as z:
            assert np.array_equal(ref,z['target'])
        lab,n=ndi.label(ref,CONN)
        assert n==int(item['components']) and n>0
        for k in range(1,n+1):
            loc=np.nonzero(lab==k)
            mask=simulated(loc)
            yield r['id'],str(k),item['source'],1,len(loc[0]),features(rgb,mask)

def train():
    start=time.monotonic()
    if (HERE/'locked.json').exists() or (HERE/'model.safetensors').exists():
        raise FileExistsError('Train in a fresh sibling directory with the same scripts')
    items=list(samples())
    ledger=[dict(id=u,region_id=i,source=s,target=t,area512=a) for u,i,s,t,a,f in items]
    counts=Counter(r['id'] for r in ledger)
    x=torch.from_numpy(np.stack([v[-1] for v in items]))
    y=torch.tensor([v[3] for v in items],dtype=torch.float32)
    assert len({v[0] for v in items if v[3]})==164
    # Class totals 2:1 for lesions. Within class, sublinear influence of
    # prolific images. Boost small and tiny lesions with shape measured on matched grids.
    weight=torch.tensor([(2.0 if t and a<=64 else 1.5 if t and a<512 else 1.)/counts[u]**.5 for u,i,s,t,a,f in items])
    for k in [0,1]: weight[y==k]*=(k+1)/(3*weight[y==k].sum())
    mu=(x*weight[:,None]).sum(0)
    sd=(((x-mu)**2*weight[:,None]).sum(0)).sqrt().clamp_min(.1)
    z=((x-mu)/sd).clamp(-3,3)
    assert torch.isfinite(z).all()
    w=torch.zeros(x.shape[1],requires_grad=True)
    b=torch.zeros(1,requires_grad=True)
    opt=torch.optim.Adam([w,b],lr=.04)
    logs=[]
    for epoch in range(1,EPOCHS+1):
        opt.zero_grad()
        loss=(bce(z@w+b,y,reduction='none')*weight).sum()+.02*w.square().sum()
        loss.backward()
        opt.step()
        with torch.no_grad():
            p=torch.sigmoid(z@w+b)
            logs.append(dict(epoch=epoch,loss_before=float(loss.detach()),mean_positive=float(p[y==1].mean()),mean_negative=float(p[y==0].mean()),weight_norm=float(w.norm())))
        if epoch%30==0 or epoch==1: print(logs[-1])
    state={'mu':mu,'sd':sd,'w':w.detach(),'bias':b.detach()}
    assert torch.isfinite(p).all() and logs[-1]['loss_before']<logs[0]['loss_before']
    # Training only. Guard every clustered proposal. Limit the learned
    # threshold to .22 and leave 20% headroom below the first eligible
    # simulated lesion score, including all tiny targets.
    protected=[q for q,v in zip(p.tolist(),items) if v[3] and not guard(v[-1])]
    threshold=min(.22,.8*min(protected,default=1))
    print('eligible positives',len(protected),'threshold',threshold)
    source=OUT/'17_Multiscale/Maps'
    ids=json.loads((source/'A_screen.json').read_text())['ids']
    assert ids==json.loads((source/'context_screen.json').read_text())['ids']
    aa,cc=[np.load(source/(k+'_screen.npy'),mmap_mode='r') for k in ('A','context')]
    cal=[]
    for uid in sorted({v[0] for v in items if not v[3]}):
        j=ids.index(uid)
        support=int((aa[j]>=.90).sum())
        ctx=float(cc[j].max())
        fit=next(r for r in read(ROOT/'Split/train.csv') if r['image_id']==uid)
        with Image.open(OUT/'22_FP_Review'/fit['image']) as raw:
            im=ImageOps.exif_transpose(raw).convert('RGB')
        maximum=max(q for q,v in zip(p.tolist(),items) if v[0]==uid)
        why=protection(im,aa[j],cc[j]) or next((e for v in items if v[0]==uid and (e:=guard(v[-1]))),'')
        cal.append(dict(id=uid,core=support,context=ctx,score=maximum,protection=why,
            eligible=int(not why),cleared=int(not why and maximum<threshold)))
    print('eligible',sum(v['eligible'] for v in cal),'cleared',sum(v['cleared'] for v in cal))
    save(HERE/'calibration.csv',cal)
    for r,q,v,entry in zip(ledger,p.tolist(),weight.tolist(),items,strict=True):
        r.update(score=q,weight=v,epochs=EPOCHS,guard=guard(entry[-1]))
    assert not any(r['target'] and not r['guard'] and r['score']<threshold for r in ledger)

    save(HERE/'replay.csv',ledger)
    save(HERE/'history.csv',logs)
    save_file(state,str(HERE/'model.safetensors'))
    assert torch.equal(scores(load_file(str(HERE/'model.safetensors')),x),p)
    pos=[r for r in ledger if r['target']]
    neg=[r for r in ledger if not r['target']]
    info=dict(epochs=EPOCHS,optimizer='Adam',lr=.04,l2=.02,parameters=w.numel()+1,
        threshold=threshold,base='joint_veto',selection='terminal epoch, training-only cutoff',torch=str(torch.__version__),
        eligible_positive_regions=len(protected),negative_masks=len(neg),negative_photos=len({r['id'] for r in neg}),negative_pixels=sum(r['area512']//16 for r in neg),
        positive_photos=len({r['id'] for r in pos}),positive_regions=len(pos),small=sum(r['area512']<512 for r in pos),tiny=sum(r['area512']<=64 for r in pos),
        seconds=time.monotonic()-start,sha256={p:sha(HERE/p) for p in ('verifier.py','train.py','score.py','predict24.py','model.safetensors','replay.csv','history.csv','calibration.csv','../Split/train.csv','../Split/eval.csv','../Decisions/regions.csv','../../17_Multiscale/Training/logs/roster.csv','../../17_Multiscale/selected.json','../../17_Multiscale/Blind/veto.py')})
    (HERE/'locked.json').write_text(json.dumps(info,indent=2))
    print(info)
if __name__=='__main__':train()


