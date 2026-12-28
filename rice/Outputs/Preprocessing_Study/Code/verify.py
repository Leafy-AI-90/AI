"""Independent counts, paired photo resampling and audit trail."""
from data import *
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment
root=Path(__file__).resolve().parents[1];p=root/'Results'
def read(f):return list(csv.DictReader(open(p/f,encoding='utf-8-sig')))
def audit():
    tags=['encoder','all95','res256','res512',*'ABCDEFG']
    fit=[read(f'fit{s}.csv') for s in (256,512)]
    assert [r['sha'] for r in fit[0]]==[r['sha'] for r in fit[1]]
    assert len(set(r['sha'] for r in fit[0]))==240
    info=read('per_image.csv');scores=read('mask_benchmark.csv');cases=read('small116.csv')
    truth=np.load(p/'truth.npz');ids=truth['ids'];Y=truth['y']
    lbl={r['id']:r['label'] for r in info}
    blast=np.array([lbl[i]=='Blast' for i in ids]);exclude=blast&(ids!='PS80')
    sums=[];pairs=[];matches={};leaf=[]
    for k in tags:
        obj=np.load(p/(k+'_prob.npz'));assert list(obj['ids'])==list(ids)
        P=obj['probability']>=float(obj['threshold']);score=next(r for r in scores if r['method']==k)
        def iou(m):return np.sum(P[m]&Y[m])/np.sum(P[m]|Y[m])
        assert abs(iou(blast)-float(score['IoU']))<1e-8
        hits=0;fp=0;tiny=0
        for i in np.flatnonzero(blast):
            gt,n=label(Y[i],np.ones((3,3)));pr,m=label(P[i],np.ones((3,3)))
            a=np.bincount(gt.ravel())[1:];b=np.bincount(pr.ravel())[1:]
            inter=np.zeros((n,m),int);common=(gt!=0)&(pr!=0)
            np.add.at(inter,(gt[common]-1,pr[common]-1),1)
            q=inter/(a[:,None]+b-inter)
            u,v=linear_sum_assignment(-q);valid=u[q[u,v]>=.5]
            hits+=int((a[valid]<32).sum());tiny+=int((a[valid]<5).sum());fp+=m-len(valid)
        assert (hits,tiny,fp)==tuple(int(score[c]) for c in ('small','tiny','unmatched'))
        sub=[r for r in cases if r['method']==k]
        matches[k]={(r['id'],r['component']):int(r['hit']) for r in sub}
        assert len(matches[k])==116
        sums.append(dict(method=k,small=hits,tiny=tiny,unmatched=fp,pooled=iou(blast),without_PS80=iou(exclude),photo_mean=np.mean([iou([i]) for i in np.flatnonzero(blast)])))
    names=sorted(set(x for x,c in matches['B']))
    assert len(names)==14
    rng=np.random.default_rng(127);ix=rng.integers(0,14,(10000,14))
    counts=np.array([sum(t[0]==x for t in matches['B']) for x in names])
    for key in matches['B']:
        leaf.append(dict(id=key[0],region=key[1],**{k:matches[k][key] for k in tags}))
    for k in 'ABCDEFG':
        for ref in ['encoder','all95','res512','A','B']:
            if ref==k:continue
            v={x:matches[k][x]-matches[ref][x] for x in matches[k]}
            dif=np.array([sum(val for t,val in v.items() if t[0]==x) for x in names])
            bootstrap=dif[ix].sum(1)/counts[ix].sum(1)
            lo,hi=np.quantile(bootstrap,[.025,.975])
            pairs.append(dict(model=k,reference=ref,new=sum(z==1 for z in v.values()),lost=sum(z==-1 for z in v.values()),net=sum(v.values()),lo=lo,hi=hi))
    savecsv(p/'paired_regions.csv',leaf);savecsv(p/'sensitivity.csv',sums);savecsv(p/'paired_uncertainty.csv',pairs)
    print('Verified pooled IoU and matching totals across all 11 variants.')
    for a in pairs:
        if a['model']=='E':print(a)
if __name__=='__main__':audit()
