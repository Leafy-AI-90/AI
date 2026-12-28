"""Grouped calibration with train split only. Each class and each photo within class have equal mass."""
from verifier import *
from collections import Counter
from safetensors.torch import save_file

torch.set_num_threads(1)
def fit(x,rr):
    ids=Counter(r['id'] for r in rr)
    y=torch.tensor([float(r['label']) for r in rr],dtype=torch.double)
    wt=torch.tensor([1/ids[r['id']] for r in rr],dtype=torch.double)
    for k in (0,1):wt[y==k]*=.5/wt[y==k].sum()
    mu=wt@x
    sd=(wt@(x-mu).square()).sqrt().clamp(min=.001)
    scale=torch.cat([torch.full((c,),1./np.sqrt(c*6*rep),dtype=torch.double) for c in (32,64,160,256) for rep in (1,2)])
    z=((x-mu)/sd).clamp(-4,4)*scale
    root=wt[:,None].sqrt()
    design=(z-wt@z)*root
    # Weighted least squares with an unpenalized intercept, solved in the dual.
    beta=design.T@torch.linalg.solve(design@design.T+.006*torch.eye(len(y),dtype=torch.double),root[:,0]*(y-.5))
    return dict(mu=mu,sd=sd,w=beta*scale,bias=.5-(wt@z)@beta)

def run():
    assert not (HERE/'locked.json').exists()
    rows=read(HERE/'samples.csv')
    x=torch.from_numpy(np.load(HERE/'features.npy')).double()
    for k in ('0','1'):
        groups=sorted({r['group'] for r in rows if r['label']==k})
        for r in rows:
            if r['label']==k:r['fold']=groups.index(r['group'])%5
    for j in [0,1,2,3,4,-1]:
        train=[i for i,r in enumerate(rows) if r['fold']!=j and (r['hit']=='1' or r['label']=='0')]
        w=fit(x[train],[rows[i] for i in train])
        for r,v in zip(rows,score(w,x),strict=True):
            if j==-1:r['score']=v
            elif r['fold']==j:r['oof']=v
    cal=[]
    for uid in sorted({r['id'] for r in rows}):
        rr=[r for r in rows if r['id']==uid]
        cal.append(dict(id=uid,label=int(rr[0]['label']),score=max(r['score'] for r in rr),oof=max(r['oof'] for r in rr),guard=rr[0]['guard']))
    eligible=[r for r in cal if not r['guard']]
    neg=[r for r in eligible if not r['label']]
    pos=[r for r in eligible if r['label']]
    # Require an unusually low lesion score for both held-out and refit negatives.
    # Preserve every eligible fit-positive photo with 0.15 score units of extra margin.
    t=min(.2,np.quantile([r['oof'] for r in neg],.2),np.quantile([r['score'] for r in neg],.5),min([min(r['score'],r['oof']) for r in pos]+[1])-.15)
    print('eligible',len(pos),len(neg),'threshold',t)
    for r in cal:
        r['cleared']=int(not r['guard'] and r['score']<t)
        r['oof_cleared']=int(not r['guard'] and r['oof']<t)
        assert not (r['label'] and (r['cleared'] or r['oof_cleared']))
        if not r['guard']:print(r)
    save(HERE/'calibration.csv',cal)
    save(HERE/'fit_regions.csv',rows)
    save_file(w,str(HERE/'head.safetensors'))
    names=['head.safetensors','verifier.py','prepare.py','fit_head.py','extract.py','score.py','predict_deep.py','features.npy','samples.csv','fit_regions.csv','calibration.csv','../Split/train.csv','../../12_Augmentation/Training/A/model.safetensors','../../09_Reviewed/Training/res256/model.safetensors','../../17_Multiscale/Training/logs/roster.csv','../../13_Hard_Negatives/Training/cache/train.csv']
    metadata=dict(base='joint_veto',threshold=float(t),positive_alerts=len(cal)-26,fit_clears=sum(r['cleared'] for r in cal),fold_clears=sum(r['oof_cleared'] for r in cal),torch=str(torch.__version__),accept='At least one reserved No lesion cleared, no Blast, ambiguous review, archive or benchmark alerts lost, no matched lesion losses at either grid.',sha256={p:sha(HERE/p) for p in names})
    (HERE/'locked.json').write_text(json.dumps(metadata,indent=2))
if __name__=='__main__':run()

