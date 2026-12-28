"""Fit/dev evidence only. Evaluate each mask at its own resolution."""
from tile_consensus import *
import samples
import json, time, zipfile, io

def evaluate():
    roster=samples.read(MS/"Training/logs/roster.csv")
    paired=samples.read(MS.parents[0]/"04_Models/encoder/training.csv")
    archive=zipfile.ZipFile(Path.home()/"Downloads/Rice_handoff.zip")
    observations=[]
    for r in roster:
        assert r['role'] in ('fit','dev')
        if min(int(r["width"]),int(r["height"]))<MIN_SIDE: continue
        idx=int(r["index"])
        with np.load(HERE/"cache"/f"{idx:03d}.npz") as z:
            first,other,rgb,p,q=[z[k] for k in ('first','other','rgb','base128','base512')]
            seconds=float(z["seconds"])
        gt=None
        if r["kind"]=="Blast":
            assert paired[idx]['id']==r['id']
            gt=Image.open(io.BytesIO(archive.read("Rice_handoff/"+paired[idx]["mask"]))).convert('L')
            assert gt.size==(int(r['width']),int(r['height']))
        # Reuse the prepared two fields and the exact RGB reference under test.
        records,stats=proposals(first,other,rgb)
        active=bool(candidate.alert(p))
        obs=dict(index=idx,kind=r['kind'],role=r['role'],seconds=seconds,active=active,**stats)
        for side,base in [(512,q),(128,p)]:
            potential,details=attach(records,base)
            obs[f'forced{side}']=len(details)
            out=potential if active else base
            add=out&~base
            assert (out[base]).all() and not (ndi.binary_dilation(base,N)&add).any()
            if side==128: assert bool(candidate.alert(out))==active
            labs,n=ndi.label(add,N)
            assert n==(len(details) if active else 0)
            assert ndi.label(out,N)[1]==ndi.label(base,N)[1]+n
            obs[f'added{side}']=n
            obs[f'pixels{side}']=int(add.sum())
            if gt is None: continue
            target=np.asarray(gt.resize((side,side),Image.Resampling.NEAREST))>127
            t,nt=ndi.label(target,N)
            sizes=np.bincount(t.ravel())[1:]
            def hits(mask):
                x,nx=ndi.label(mask,N)
                sx=np.bincount(x.ravel())[1:]
                inter=np.bincount((x*(nt+1)+t).ravel(),minlength=(nt+1)*(nx+1)).reshape(nx+1,nt+1)[1:,1:]
                overlap=inter/(sx[:,None]+sizes[None,:]-inter)
                return np.max(overlap,axis=0,initial=0)>=.5
            old=hits(base)
            new=hits(out)
            assert not (old&~new).any()
            obs[f'strict{side}']=int((new&~old).sum())
            obs[f'tiny{side}']=int((new&~old&(sizes<=(64 if side==512 else 4))).sum())
        observations.append(obs)
    archive.close()
    summary=[]
    for role in ['fit','dev']:
        for kind in ['Blast','approved','Healthy']:
            rows=[s for s in observations if s['kind']==kind and s['role']==role]
            if not rows: continue
            totals={k:sum(s[k] for s in rows) for k in rows[0] if k not in ('index','role','kind','seconds')}
            summary.append(dict(role=role,kind=kind,count=len(rows),**totals))
    report=dict(summary=summary,observations=observations)
    for row in summary: print(row,flush=True)
    # Integration check on a single real alert. Compare fresh prediction vs cached grids.
    sample=next(r for r in observations if r['active'] and r['kind']=='Blast' and r['added512'])
    idx=sample['index']
    r,im,a,y=next(samples.training(lambda r,p:r['id']==roster[idx]['id']))
    im=im.convert("RGB")
    z=np.load(HERE/"cache"/f"{idx:03d}.npz")
    p,q=z['base128'],z['base512']
    t0=time.perf_counter()
    actual=refine(im,None,None,None,None,p,q,zoom=z['first'])
    sec=time.perf_counter()-t0
    records,_=proposals(z['first'],z['other'],z['rgb'])
    for side,base in [(128,p),(512,q)]:
        assert np.array_equal(actual[f'mask{side}'],attach(records,base)[0])
    assert not refine(im,None,None,None,None,np.zeros_like(p),q)['eligible']
    assert not refine(im.resize((512,512)),None,None,None,None,p,q)['eligible']
    grid=np.random.default_rng(21).uniform(size=(1152,1152))
    assert np.isclose(grid.mean(),area_down(area_down(grid,512).T,512).mean())
    assert np.allclose(area_down(np.ones((1,1152)),512),1)
    report['integration']=dict(index=idx,seconds_incremental=sec,threads=candidate.torch.get_num_threads(),
                               exact=True,diagnostics=actual['diagnostics'])
    print('integration',report['integration'],flush=True)
    (HERE/'development.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    evaluate()

