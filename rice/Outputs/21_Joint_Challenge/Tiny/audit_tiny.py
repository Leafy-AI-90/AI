from tiny import refine,active
from prepare_tiny import samples, HERE
from collections import Counter
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
import json, csv
N=np.ones((3,3),bool)
def stats(y,p):
    g,n=ndi.label(y,N)
    k,m=ndi.label(p,N)
    j=np.bincount((g*(m+1)+k).ravel(),minlength=(n+1)*(m+1)).reshape(n+1,m+1)
    areas=j.sum(1)[1:]
    i=j[1:,1:]
    mat=i/np.maximum(areas[:,None]+j.sum(0)[None,1:]-i,1)
    u,v=linear_sum_assignment(mat,maximize=True)
    hits=u[mat[u,v]>=.5]
    tiny=areas<=4*(len(y)//128)**2
    return set(hits),dict(hits=len(hits),misses=n-len(hits),unmatched=m-len(hits),tiny=int(tiny[hits].sum()),targets_tiny=int(tiny.sum()),
                         splits=int(((i>0).sum(1)>1).sum()),merges=int(((i>0).sum(0)>1).sum()),
                         tp=int((y&p).sum()),fp=int((~y&p).sum()),fn=int((y&~p).sum()))

def run(write=False):
    totals={};checks=Counter();rows=[]
    for row,im,a,y in samples():
        role=row["role"]
        checks[role+"_images"]+=1
        with np.load(HERE/f"cache/{row['index']}.npz") as v:
            p,q,c=v["base128"],v["base512"],v["c"]
        out=refine(im,a,c,None,None,p.copy(),q.copy())
        assert active(p)==active(out['mask128'])
        if out["eligible"]: checks[role+"_"+row["kind"]+"_eligible"]+=1
        if out["added512"]: checks[role+"_"+row["kind"]+"_changed"]+=1
        for s,prior in [(128,p),(512,q)]:
            after=out[f"mask{s}"]
            assert not (prior&~after).any() and not (ndi.maximum_filter(prior,3)&(after&~prior)).any()
            assert ndi.label(after,N)[1]-ndi.label(prior,N)[1]==out[f"added{s}"]
            if not y:continue
            h1,old=stats(y[s],prior)
            h2,new=stats(y[s],after)
            if h1-h2:raise AssertionError("lost prior hit")
            if out[f'added{s}']:
                print(role,row['index'],s,out[f'added{s}'],{k:new[k]-old[k] for k in old if old[k]!=new[k]})
            for name,result in [("old",old),("new",new)]:
                totals.setdefault(f"{role}_{s}_{name}",Counter()).update(result)
                rows.append(dict(index=row["index"],role=role,side=s,model=name,**result))
    report=dict(checks=checks,totals=totals)
    print(json.dumps(report))
    if write:
        with (HERE/'development.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        (HERE/'development.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    run(True)
