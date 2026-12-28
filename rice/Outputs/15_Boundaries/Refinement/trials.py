"""Compare fixed development candidates using the same A_filtered input."""
from dev_data import *
from refine import *

def totals(rows):
    keys=list(rows[0])
    r={k:sum(a[k] for a in rows) for k in keys}
    precision=r["yp"]/max(1,r["ep"])
    recall=r["py"]/max(1,r["ey"])
    return dict(iou=r["tp"]/max(1,r["tp"]+r["fp"]+r["fn"]),bf=2*precision*recall/max(precision+recall,1e-8),**r)

def candidates(base,a,c,n,side):
    p=policy.project(a,side)
    q=policy.project(n,side) if n is not None else p
    prob=.5*(p+q)
    yield "base",base
    for lim,neighbors in [(.95,5),(.97,6),(.98,7),(.99,8),(.995,8)]:
        yield f"trim_{lim}_{neighbors}",trim(base,prob,lim,neighbors,0.)
    for floor in (.65,.35,.10):
        for radius in (1,2,3):
            yield f"bridge_{floor}_{radius}",bridge(base,prob,floor,radius)
        for peak in (.985,.999):
            yield f"recover_{floor}_{peak}",recover(base,p,q,c,floor,peak)

def run():
    from collections import defaultdict
    scores=defaultdict(list)
    rows=[]
    for r,im,a,c,y in dev():
        if r["label"]!="Blast":continue
        for s in (128,512):
            base=filtered(a,c,im,s)[0]
            seen={}
            for mode,pred in candidates(base,a,c,None,s):
                key=pred.tobytes()
                if key not in seen:
                    seen[key]=score(y[s],pred)
                m,h,small=seen[key]
                if mode=="base":prior=h
                scores[s,mode].append(dict(**m,lost=len(prior-h),gain=len(h-prior),small_lost=len((prior-h)&small)))
    for (side,mode),rs in scores.items():
        m=totals(rs)
        rows.append(dict(side=side,mode=mode,**m))
    save("spatial_dev.csv",rows)
    for r in sorted(rows,key=lambda r:r["side"]):
        print(*(round(r[k],5) for k in ("side","iou","bf","splits","merges","unmatched","small_hits","lost","gain","small_lost")),r["mode"])
if __name__=="__main__":run()
