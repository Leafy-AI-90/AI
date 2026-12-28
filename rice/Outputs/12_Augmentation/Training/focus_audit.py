"""Replay the exact sample geometry and count surviving training regions, never evaluation data."""
from study import *
torch.set_num_threads(1)
X,Y,N,records,*_=ref.dataset(512)
out=[]
for tag in ('B','D'):
    log={r['id']:r for r in read(here/tag/'exposures.csv')}
    for key,r in enumerate(records):
        if r['kind']=='Brownspot':continue
        y=Y[key].float()
        ids,num=label(y[0].numpy(),np.ones((3,3)))
        areas=np.bincount(ids.ravel())
        small=np.flatnonzero((areas<512)&(areas>=1)&(np.arange(len(areas))>0))
        if len(small)==0:continue
        focus=small[len(small)//2]
        # Reuse the same draw and interpolation kernel to resample component indices.
        original=F.grid_sample
        grid=[]
        def capture(x,g,*args,**kwargs):
            if kwargs.get('mode')=='nearest':grid.append(g)
            return original(x,g,*args,**kwargs)
        try:
            F.grid_sample=capture
            _,ty,_,_,info=sample(X[key].float()/255,y,N[key].float(),key,tag,r['kind'])
        finally:
            F.grid_sample=original
        assert len(grid)==1 and not info['fallback']
        after=original(torch.from_numpy(ids)[None,None].float(),grid[0],mode='nearest',align_corners=False)
        assert torch.equal(ty,after[0]>0) and int(ty.sum())==int(log[r['id']]['after'])
        counts=np.bincount(after[0,0].numpy().astype(int).ravel(),minlength=len(areas))
        for c in small:
            out.append(dict(arm=tag,id=r['id'],region=c,before=areas[c],after=counts[c],target=int(c==focus)))
savecsv(here/'focus_audit.csv',out)
for tag in ('B','D'):
    for target in (True,False):
        rows=[r for r in out if r['arm']==tag and bool(r['target'])==target]
        print(tag,'target',target,len(rows),'visible',sum(r['after']>0 for r in rows),'medians',np.median([r['before'] for r in rows]),np.median([r['after'] for r in rows]))

