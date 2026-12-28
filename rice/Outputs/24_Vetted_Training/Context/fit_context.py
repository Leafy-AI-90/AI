"""Fit a constrained logistic classifier, using only the designated fit photos."""
from collections import Counter
from PIL import ImageOps
from safetensors.torch import save_file
from torch.nn.functional import binary_cross_entropy_with_logits as bce
from verifier import *
from prepare import STUDY,positives
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
EPOCHS=150
def samples():
    neg=read(ROOT/'Split/train.csv')
    ids={r['image_id'] for r in neg}
    assert len(ids)==26 and len(neg)==len({r['region_id'] for r in neg})==46
    maps=STUDY/'Maps'
    index=json.loads((maps/'A_screen.json').read_text())['ids']
    assert index==json.loads((maps/'context_screen.json').read_text())['ids']
    arrays=[np.load(maps/f'{k}_screen.npy',mmap_mode='r') for k in ('A','context')]
    d=OUT/'22_FP_Review'
    for uid in sorted(ids):
        rows=[r for r in neg if r['image_id']==uid]
        first=rows[0]
        j=index.index(uid)
        a,c=(z[j] for z in arrays)
        assert sha(d/first['image'])==first['image_sha256']
        with Image.open(d/first['image']) as raw:rgb=resize(ImageOps.exif_transpose(raw).convert('RGB'))
        regs=[]
        for r in rows:
            assert sha(d/r['mask'])==r['mask_sha256'] and r['image_sha256']==first['image_sha256']
            m=np.asarray(Image.open(d/r['mask']).convert('L'))>127
            assert m.sum()==int(r['area']) and len(proposals(m))==1
            regs.append(m)
        for r,(x,guard) in zip(rows,extract(rgb,a,c,regs),strict=True):
            yield dict(id=uid,group=r['group_id'],region=r['region_id'],label=0,tiny=0,small=0,guard=guard,**dict(zip(FIELDS,x)))
    with np.load(HERE/'fit.npz') as q:
        rows=positives()
        assert [r['id'] for r in rows]==q['ids'].tolist()
        assert not ids&set(q['ids'].tolist())
        assert not {r['sha'] for r in rows}&{r['image_sha256'] for r in neg}
        for r,rgb,c,raw in zip(rows,q['rgb'],q['c'],q['mask'],strict=True):
            with np.load(STUDY/f"Training/cache/{int(r['index']):03}.npz") as data:
                a=data['teacher']
                y=data['target'].astype(bool)
            ref,num=ndi.label(y,CONN)
            sizes=np.bincount(ref.ravel())
            regs=proposals(raw)
            for i,(m,(x,guard)) in enumerate(zip(regs,extract(rgb,a,c,regs),strict=True),1):
                # No label for missed annotations or unmatched proposals. A tiny overlap
                # is included to bias towards retaining ambiguous true positives.
                hits=np.unique(ref[expand(m)&(a>=.9)&y])
                if not hits.size:continue
                yield dict(id=r['id'],group='fit-'+r['fold_group'],region=str(i),label=1,
                           tiny=int(sizes[hits].min()<=64),small=int(sizes[hits].min()<512),guard=guard,**dict(zip(FIELDS,x)))

def fit(records):
    counts=Counter(q['id'] for q in records)
    x=torch.tensor([[q[k] for k in FIELDS] for q in records],dtype=torch.float32)
    y=torch.tensor([q['label'] for q in records],dtype=torch.float32)
    weight=torch.tensor([(1.+.5*q['small']+.5*q['tiny'])/counts[q['id']] for q in records])
    for k in (0,1):weight[y==k]*=(1+k)/(3*weight[y==k].sum())
    mu=(weight[:,None]*x).sum(0)
    sd=(((x-mu)**2*weight[:,None]).sum(0)).sqrt().clamp_min(.02)
    z=((x-mu)/sd).clamp(-3,3)
    assert torch.isfinite(z).all()
    w=torch.zeros(x.shape[1],requires_grad=True)
    b=torch.zeros(1,requires_grad=True)
    opt=torch.optim.Adam([w,b],lr=.04)
    logs=[]
    for epoch in range(1,EPOCHS+1):
        opt.zero_grad()
        loss=(bce(z@w+b,y,reduction='none')*weight).sum()+.025*w.square().sum()
        loss.backward()
        opt.step()
        with torch.no_grad():
            # Stronger support from C, all else equal, must never reduce the score.
            w[:7].clamp_(min=0)
        logs.append(dict(epoch=epoch,loss_before=float(loss.detach())))
    state={'mu':mu,'sd':sd,'w':w.detach(),'bias':b.detach()}
    assert logs[-1]['loss_before']<logs[0]['loss_before']
    return state,logs,scores(state,x).tolist()

def run():
    if (HERE/'locked.json').exists():raise FileExistsError('Locked')
    records=list(samples())
    for label in (0,1):
        groups=sorted({q['group'] for q in records if q['label']==label})
        for q in records:
            if q['label']==label:q['fold']=groups.index(q['group'])%5
    for f in range(5):
        w,_,_=fit([q for q in records if q['fold']!=f])
        for q in records:
            if q['fold']==f:
                q['oof']=float(scores(w,torch.tensor([q[k] for k in FIELDS])))
    state,logs,p=fit(records)
    for r,v in zip(records,p,strict=True):r['score']=v
    calibration=[]
    for uid in sorted({q['id'] for q in records}):
        rr=[r for r in records if r['id']==uid]
        calibration.append(dict(id=uid,label=rr[0]['label'],score=max(r['score'] for r in rr),
                                oof=max(r['oof'] for r in rr),protected=int(any(r['guard'] for r in rr))))
    # Stop at first threshold that clears at least 5 negatives in both fit
    # and out-of-fold scores. Protect every positive component in both checks.
    pos=[r for r in records if r['label']]
    eligible=[r for r in pos if not r['guard']]
    cap=min([min(q['score'],q['oof']) for q in eligible]+[1.])
    threshold=0.
    for t in [.20,.25,.30,.35,.40,.45]:
        if t>=cap:break
        threshold=t
        n=sum(not q['protected'] and max(q['score'],q['oof'])<t for q in calibration)
        if n>=5:break
    for q in calibration:q['cleared']=int(not q['protected'] and q['score']<threshold)
    assert not any(r['label'] and r['cleared'] for r in calibration)
    print('fit eligible positives',len(eligible),'threshold',threshold)
    print('fit cleared',sum(r['cleared'] for r in calibration))
    print(dict(zip(FIELDS,state['w'].tolist())))
    save(HERE/'replay.csv',records)
    save(HERE/'calibration.csv',calibration)
    save(HERE/'history.csv',logs)
    save_file(state,str(HERE/'model.safetensors'))
    print('positive photos',len({r['id'] for r in pos}))
    paths=['fit_context.py','prepare.py','verifier.py','score.py','predict_context.py','model.safetensors','replay.csv',
           'history.csv','calibration.csv','../Split/train.csv','../../17_Multiscale/Training/logs/roster.csv',
           '../../17_Multiscale/Blind/veto.py','../../17_Multiscale/selected.json',
           '../../09_Reviewed/Training/res256/model.safetensors','../../12_Augmentation/Training/A/model.safetensors']
    info=dict(base='joint_veto',epochs=EPOCHS,threshold=threshold,optimizer='Adam',lr=.04,l2=.025,torch=str(torch.__version__),
              negative_photos=26,negative_components=46,fit_annotated=164,positive_photos=len({r['id'] for r in pos}),
              positive_components=len(pos),tiny_overlap=sum(q['tiny'] for q in pos),small_overlap=sum(q['small'] for q in pos),
              accepted='zero losses vs joint_veto on Blast photos, possible photos, and all benchmark lesion matches including small and tiny at 128 and 512, plus >0 cleared reserved confirmed negatives',
              sha256={p:sha(HERE/p) for p in paths})
    (HERE/'locked.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':run()
