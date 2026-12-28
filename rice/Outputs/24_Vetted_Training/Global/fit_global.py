"""Fit a nonnegative logistic photo score and lock it before running score.py."""
import sys
from collections import Counter
import scipy
from scipy.optimize import minimize
from PIL import ImageOps
from verifier import *
from prepare import STUDY,positives

def data():
    rows=read(ROOT/'Split/train.csv')
    uids=sorted({row['image_id'] for row in rows})
    assert len(uids)==26 and len({r['region_id'] for r in rows})==len(rows)==46
    review=OUT/'22_FP_Review'
    maps=STUDY/'Maps'
    index=json.loads((maps/'A_screen.json').read_text())['ids']
    assert index==json.loads((maps/'context_screen.json').read_text())['ids']
    arrays=[np.load(maps/f'{k}_screen.npy',mmap_mode='r') for k in ('A','context')]
    for uid in uids:
        rr=[r for r in rows if r['image_id']==uid]
        row=rr[0]
        assert sha(review/row['image'])==row['image_sha256']
        for r in rr:
            assert sha(review/r['mask'])==r['mask_sha256'] and row['group_id']==r['group_id']
        with Image.open(review/row['image']) as im:
            rgb=np.asarray(ImageOps.exif_transpose(im).convert('RGB').resize((512,512), Image.Resampling.BICUBIC))
        a,c=(v[index.index(uid)] for v in arrays)
        yield uid,row['group_id'],0,False,False,extract(rgb,a,c)
    pos=positives()
    assert len(pos)==164
    assert not set(uids)&{r['id'] for r in pos}
    assert not {r['image_sha256'] for r in rows}&{r['sha'] for r in pos}
    with np.load(HERE/'fit.npz') as f:
        assert f['ids'].tolist()==[r['id'] for r in pos]
        for r,rgb,c,raw in zip(pos,f['rgb'],f['c'],f['mask'],strict=True):
            # Protect every alert on a positive photo, even if it misses the marked lesion.
            if not proposals(raw): continue
            with np.load(STUDY/f"Training/cache/{int(r['index']):03}.npz") as t:
                a=t['teacher']
                assert t['target'].any()
            yield r['id'],'fit-'+r['fold_group'],1,int(r['small'])>0,int(r['tiny'])>0,extract(rgb,a,c)

def fit(x,y,weight):
    weights=weight.copy()
    for target in (0,1):
        weights[y==target]*=(1.+target)/(3.*weights[y==target].sum())
    mu=weights@x
    sd=np.maximum(np.sqrt(weights@((x-mu)**2)),1e-5)
    z=np.clip((x-mu)/sd,-3.,3.)
    def loss(theta):
        w=theta[:-1]
        v=z@w+theta[-1]
        cost=weights@(np.logaddexp(0.,v)-v*y)+.025*(w@w)
        diff=weights*(expit(v)-y)
        return cost,np.r_[diff@z+.05*w,diff.sum()]
    history=[]
    def record(theta):
        history.append(dict(step=len(history),loss=loss(theta)[0]))
    init=np.zeros(x.shape[1]+1)
    record(init)
    res=minimize(loss,init,jac=True,method='L-BFGS-B',bounds=[(0.,None)]*x.shape[1]+[(None,None)],
                 callback=record,options={'ftol':1e-12})
    assert res.success and res.fun<history[0]['loss']
    return dict(w=res.x[:-1],b=res.x[-1],mu=mu,sd=sd),history

def train(preview):
    if (HERE/'locked.json').exists(): raise FileExistsError('Locked')
    records=[]
    for uid,group,label,small,tiny,(x,guard) in data():
        records.append(dict(id=uid,group=group,label=label,small=int(small),tiny=int(tiny),guard=guard,
                            **dict(zip(FIELDS,x,strict=True))))
    for label in (0,1):
        groups=sorted({r['group'] for r in records if r['label']==label})
        for r in records:
            if r['label']==label: r['fold']=groups.index(r['group'])%5
    y=np.array([r['label'] for r in records])
    x=np.array([[r[k] for k in FIELDS] for r in records])
    assert np.isfinite(x).all()
    freq=Counter(r['group'] for r in records)
    weight=np.array([(1+.5*r['small']+.5*r['tiny'])/freq[r['group']] for r in records])
    oof=np.zeros(len(y))
    folds=np.array([r['fold'] for r in records])
    for i in range(5):
        fit_idx=folds!=i
        par,_=fit(x[fit_idx],y[fit_idx],weight[fit_idx])
        oof[~fit_idx]=probability(par,x[~fit_idx])
    par,history=fit(x,y,weight)
    score=probability(par,x)
    eligible=np.array([not r['guard'] for r in records])
    floor=np.minimum(oof,score)[y==1].min()
    cap=np.minimum(oof,score)[(y==1)&eligible].min(initial=1.)
    print('eligible positive floor',cap,'all positive floor',floor)
    print('photo counts by label and guard',Counter((r['label'],r['guard']) for r in records))
    threshold=0.
    for t in (.005,.010,.015,.020,.025,.030,.040,.050):
        if t>=.8*floor: break
        threshold=t
        if np.sum(eligible&(np.maximum(oof,score)<t))>=6: break
    print('threshold',threshold)
    for r,p,q in zip(records,score,oof,strict=True):
        r.update(score=p,oof=q,cleared=int(not r['guard'] and p<threshold))
        if not r['guard'] or r['label'] and min(p,q)<.4:
            print(r['id'],r['guard'],round(p,3),round(q,3),r['cleared'])
    print(dict(zip(FIELDS,par['w'].tolist())))
    print('cleared',sum(r['cleared'] for r in records))
    assert not any(r['label'] and r['cleared'] for r in records)
    if preview:return
    save(HERE/'calibration.csv',records)
    save(HERE/'history.csv',history)
    np.savez(HERE/'model.npz',**par)
    paths=['fit_global.py','prepare.py','verifier.py','score.py','predict_global.py','run.ps1',
           'model.npz','history.csv','calibration.csv','../Split/train.csv',
           '../../17_Multiscale/Training/logs/roster.csv','../../17_Multiscale/Blind/veto.py',
           '../../17_Multiscale/selected.json','../../09_Reviewed/Training/res256/model.safetensors',
           '../../12_Augmentation/Training/A/model.safetensors']
    info=dict(base='joint_veto',features=FIELDS,threshold=threshold,optimizer='L-BFGS-B',l2=.025,
              scipy=scipy.__version__,numpy=np.__version__,fit_negatives=26,positive_photos=int(y.sum()),
              fit_cache_sha256=sha(HERE/'fit.npz'),positive_pool=164,fit_positive_floor=floor,unprotected_floor=cap,
              accepted='No lost Blast, possible or mixed alerts. No lost lesion matches at 128 or 512. Clear >=1 reserved approve_fp.',
              sha256={p:sha(HERE/p) for p in paths})
    (HERE/'locked.json').write_text(json.dumps(info,indent=2))

if __name__=='__main__':
    train('--preview' in sys.argv)

