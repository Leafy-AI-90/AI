"""Fit a new regional classifier with only Round 24 training examples and historical fit positives."""
from collections import Counter
import torch
import numpy as np
import json
from safetensors.torch import save_file,load_file
from regions import HERE,ROOT,read,save,sha,scores,descriptor,reasons
from train_edge import items

def fit():
    if not __debug__ or (HERE/'locked.json').exists():raise RuntimeError('Use a fresh study folder without -O')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(2410)
    ledger=[]
    vectors=[]
    for uid,k,kind,target,rgb,m in items():
        ok,x=descriptor(rgb,m)
        vectors.append(x)
        ledger.append(dict(id=uid,region=k,source=kind,target=target,eligible=int(ok)))
    neg=[r for r in ledger if not r['target']]
    pos=[r for r in ledger if r['target']]
    assert len(neg)==46 and len({r['id'] for r in neg})==26
    assert len({r['id'] for r in pos})==164 and len(pos)==823
    assert {r['region'] for r in neg}=={r['region_id'] for r in read(ROOT/'Split/train.csv')}
    x=torch.from_numpy(np.stack(vectors))
    y=torch.tensor([r['target'] for r in ledger],dtype=torch.float32)
    count=Counter(r['id'] for r in ledger)
    weight=torch.tensor([dict(proposal=2.,small=2.,tiny=3.).get(r['source'],1.)/count[r['id']]**.5 for r in ledger])
    for k in (0,1):weight[y==k]*=(k+1)/(3*weight[y==k].sum())
    mu=(x*weight[:,None]).sum(0)
    sd=(((x-mu)**2*weight[:,None]).sum(0)).sqrt().clamp_min(.01)
    z=((x-mu)/sd).clamp(-3,3)
    w=torch.zeros(x.shape[1],requires_grad=True)
    b=torch.zeros(1,requires_grad=True)
    opt=torch.optim.Adam([w,b],lr=.04)
    logs=[]
    for epoch in range(1,121):
        opt.zero_grad()
        per=torch.nn.functional.binary_cross_entropy_with_logits(z@w+b,y,reduction='none')
        loss=(per*weight).sum()+.025*w.square().sum()
        loss.backward()
        opt.step()
        logs.append(dict(epoch=epoch,objective_before=float(loss.detach())))
    state={'mu':mu,'sd':sd,'w':w.detach(),'bias':b.detach()}
    vals=scores(state,x)
    assert torch.isfinite(vals).all() and logs[-1]['objective_before']<logs[0]['objective_before']
    for row,p,v in zip(ledger,vals.tolist(),weight.tolist(),strict=True):
        row.update(score=p,weight=v,reason='positive_replay')
    threshold=max(0.,min([.20]+[r['score']-.025 for r in pos if r['eligible']]))
    for uid in sorted({r['id'] for r in neg}):
        group=[r for r in neg if r['id']==uid]
        why=reasons([r['eligible'] for r in group],[r['score'] for r in group],threshold)
        for row,reason in zip(group,why,strict=True):row['reason']=reason
    save(HERE/'fit.csv',ledger)
    save(HERE/'history.csv',logs)
    save_file(state,str(HERE/'weights.safetensors'))
    assert torch.equal(scores(load_file(str(HERE/'weights.safetensors')),x),vals)
    paths=['regions.py','fit.py','weights.safetensors','../Training/verifier.py','../Edge/edge_model.py','../Edge/margin24.py','../Edge/train_edge.py','../../17_Multiscale/selected.json','../../17_Multiscale/Blind/veto.py']
    provenance=['fit.csv','history.csv','../Split/train.csv','../Split/eval.csv','../Decisions/regions.csv','../../17_Multiscale/Training/logs/roster.csv']
    info=dict(threshold=threshold,counts=Counter(r['source'] for r in ledger),parameters=w.numel()+1,eligible_positive=sum(r['eligible'] for r in pos),training_suppressed=sum(r['reason']=='suppress' for r in neg),sha256={p:sha(HERE/p) for p in paths},provenance={p:sha(HERE/p) for p in provenance})
    (HERE/'locked.json').write_text(json.dumps(info,indent=2))
    print(info)
if __name__=='__main__':fit()
