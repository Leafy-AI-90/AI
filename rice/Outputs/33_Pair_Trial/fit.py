"""Fit and lock ablations before scoring any historical screen holdouts."""
from pair_data import *


def train(x,y,g,pool,ix,arm,seed,log=None):
    rng=np.random.default_rng(seed)
    neg=ix[y[ix]==0]
    pos=ix[y[ix]==1]
    # Match each rejected component against up to five similar positives.
    # The distances use no class scores, pixels or regions from held-out groups.
    geom=x[:,0,:2]*[1,3]
    dist=np.linalg.norm(geom[neg,None]-geom[None,pos],axis=2)
    dist[g[neg,None]==g[None,pos]]=np.inf
    match=pos[np.argsort(dist,axis=1)[:,:5]]
    assert not (g[neg,None]==g[match]).any()
    if log is not None:
        for i,js in zip(neg,match):
            for rank,j in enumerate(js,1):
                log.append(dict(negative=int(i),positive=int(j),rank=rank,distance=np.linalg.norm(geom[i]-geom[j])))
    freq=Counter(g[ix])
    def weights(rows):
        w=np.array([1/freq[k] for k in g[rows]])
        return w/w.sum()
    # Equal class weight. Balance accepted screen positives against replay.
    prob=weights(pos)
    if arm!='original':
        new=pool[pos]=='review'
        prob[new]*=.5/prob[new].sum()
        prob[~new]*=.5/prob[~new].sum()
    wp=weights(neg)
    mu=x[ix,0].mean(0)
    sd=np.maximum(x[ix,0].std(0),1e-5)
    z=np.clip((x-mu)/sd,-3,3)
    w=np.zeros(z.shape[-1]+1)
    m=np.zeros_like(w); v=np.zeros_like(w)
    for epoch in range(1,17):
        # Constant budget in all arms, including the paired loss.
        ni=rng.choice(len(neg),128,p=wp)
        nn=neg[ni]
        pp=rng.choice(pos,128,p=prob)
        ranks=rng.integers(5,size=128)
        if arm=='paired':
            pp[:64]=match[ni[:64],ranks[:64]]
        rows=np.r_[pp,nn]
        views=rng.choice(4,256,p=[.5,1/6,1/6,1/6])
        feat=np.column_stack([z[rows,views],np.ones(len(rows))])
        grad=feat.T@(expit(feat@w)-y[rows])/len(rows)
        if arm=='paired':
            diff=feat[:64]-feat[128:192]
            grad=.6*grad+.4*(diff.T@(expit(diff@w)-1)/len(diff))
        grad[:-1]+=.06*w[:-1]
        m=.9*m+.1*grad
        v=.999*v+.001*grad**2
        w-=.025*m/(1-.9**epoch)/(np.sqrt(v/(1-.999**epoch))+1e-8)
        if epoch in CHECKPOINTS: yield epoch,np.stack([np.r_[mu,0],np.r_[sd,1],w])


def predict(model,x):
    mu,sd,w=model
    return expit(np.clip((x-mu[:-1])/sd[:-1],-3,3)@w[:-1]+w[-1])


def fit():
    r=read(H/'training.csv')
    x=np.load(H/'features.npy')
    y=np.array([int(a['target']) for a in r])
    g=np.array([a['group'] for a in r])
    fold=np.array([int(a['fold']) for a in r])
    pool=np.array([a['pool'] for a in r])
    models={}; reports=[]; oofrows=[]; matches=[]
    for arm in ARMS:
        eligible=(pool!='review') if arm=='original' else np.ones(len(y),bool)
        ix=np.flatnonzero(eligible)
        pos=ix[y[ix]==1]; neg=ix[y[ix]==0]
        scores=defaultdict(dict)
        for seed in SEEDS:
            oof={e:np.full(len(y),np.nan) for e in CHECKPOINTS}
            for k in range(5):
                train_idx=ix[fold[ix]!=k]; val=ix[fold[ix]==k]
                assert not set(g[train_idx])&set(g[val])
                for epoch,par in train(x,y,g,pool,train_idx,arm,seed):
                    oof[epoch][val]=predict(par,x[val,0])
            log=matches if arm=='paired' and seed==SEEDS[0] else None
            for epoch,par in train(x,y,g,pool,ix,arm,seed,log):
                pred=predict(par,x[:,0])
                valid=oof[epoch]
                assert np.isfinite(valid[ix]).all()
                # Protect every single supervised positive in both views of fitting.
                t=float(min(valid[pos].min(),pred[pos].min())*.95)
                key=f'{arm}_{seed}_{epoch}'
                models[key]=par
                reports.append(dict(arm=arm,seed=seed,epoch=epoch,threshold=t,
                    oof_auc=float(((valid[pos,None]>valid[None,neg])+.5*(valid[pos,None]==valid[None,neg])).mean()),
                    oof_rejected=int((valid[neg]<t).sum()),negatives=len(neg),positives=len(pos),
                    oof_positive_losses=int((valid[pos]<t).sum())))
                scores[epoch][seed]=(valid,t)
        # Choose one epoch by mean internal ranking quality, tie-break earlier.
        best=max(CHECKPOINTS,key=lambda e:np.mean([a['oof_auc'] for a in reports if a['arm']==arm and a['epoch']==e]))
        for a in reports:
            if a['arm']==arm: a['selected']=int(a['epoch']==best)
        for j in ix:
            oofrows.append(dict(arm=arm,epoch=best,region_id=r[j]['region_id'],group=g[j],target=y[j],fold=fold[j],
                **{f'seed_{s}':scores[best][s][0][j] for s in SEEDS},
                unanimous_reject=int(all(b[j]<t for b,t in scores[best].values()))))
        print(arm,best,[a for a in reports if a['arm']==arm and a['selected']])
    for m in matches:
        for k in ['negative','positive']:
            m[k]=r[m[k]]['region_id']
    write('pairs.csv',matches)
    write('validation.csv',reports)
    write('oof.csv',oofrows)
    np.savez(H/'models.npz',**models)
    paths=[H/k for k in ['training.csv','replay.csv','features.npy','pair_data.py','fit.py','models.npz','pairs.csv','oof.csv','validation.csv']]
    paths += [S/'train.csv',S/'eval.csv',I/'cases.csv',FIT,C/'reviewed.npz']
    save('locked.json',dict(arms=ARMS,seeds=SEEDS,epochs=CHECKPOINTS,folds=5,
        selection='Max mean group OOF AUC per arm. 0.95 times lowest positive OOF or in-fit score per seed.',
        decision='Veto iff every Joint_veto region is below threshold for every selected seed. No segmentation changes.',
        inputs={p.relative_to(O).as_posix():sha(p) for p in paths}))


if __name__=='__main__':
    fit()

