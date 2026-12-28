"""Replay the frozen A-only and A+B variants on all thirty development photos."""
import hashlib
import time
from collections import defaultdict
from dev_data import *
from trials import totals
from refine import variants,alert,MODES,refine,bridge,trim,recover


def tests():
    m=np.zeros((128,128),bool)
    m[20:24,12:16]=True
    m[20:23,17:19]=True
    p=m.astype(np.float32)*.97
    assert np.array_equal(bridge(m,p),m)
    p[20:24,16]=.75
    assert label(bridge(m,p),N)[1]==1
    hole=np.zeros_like(m)
    hole[20:30,20:30]=True
    hole[24,24]=False
    assert bridge(hole,hole.astype(np.float32)).sum()==100
    weak=np.zeros_like(m)
    weak[20:23,18:20]=True
    p[20:23,17:21]=.77
    p[weak]=.955
    enlarged=recover(weak,p,p,np.zeros_like(p))
    assert enlarged.sum()>weak.sum()
    assert label(enlarged,N)[1]==1
    # Trimming must not disconnect two lobes joined by weak tissue.
    shape=np.zeros_like(m)
    shape[20:28,20:28]=True
    shape[20:28,30:38]=True
    shape[23,28:30]=True
    prob=shape.astype(np.float32)
    prob[23,28:30]=.90
    assert np.array_equal(trim(shape,prob),shape)


def run():
    locked=json.loads((HERE/"locked.json").read_text())
    for name,h in locked["sha256"].items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==h
    tests()
    B=np.load(HERE.parent/"Training/cache/dev_student.npy",mmap_mode="r")
    assert B.shape==(30,512,512)
    output=defaultdict(list)
    records=[]
    times=[]
    for j,(r,im,a,c,y) in enumerate(dev()):
        for s in (128,512):
            base=filtered(a,c,im,s)[0]
            basem,prev,small=score(y[s],base)
            for arm,new in (("A",None),("B",B[j])):
                before=time.monotonic()
                all_modes=variants(im,a,c,new,s)
                times.append(dict(id=r["id"],grid=s,arm=arm,elapsed_seconds=time.monotonic()-before))
                assert set(all_modes)==set(MODES)
                if j==0:
                    assert np.array_equal(all_modes["joint"],refine(im,a,c,new,s,"joint"))
                if s==128:
                    for mode in ("bridge","edges","recover","full"):
                        assert alert(all_modes[mode])==alert(base)
                seen={base.tobytes():(basem,prev,small)}
                for mode,p in dict(filtered=base,**all_modes).items():
                    assert p.shape==base.shape and p.dtype==bool
                    key=p.tobytes()
                    if key not in seen:
                        seen[key]=score(y[s],p)
                    m,h,tinyset=seen[key]
                    stat=dict(**m,lost=len(prev-h),gain=len(h-prev),small_lost=len((prev-h)&small),
                              changed=int((p!=base).sum()),added=int((p&~base).sum()),removed=int((base&~p).sum()),
                              photo_lost=int(s==128 and alert(base) and not alert(p)),photo_added=int(s==128 and alert(p) and not alert(base)))
                    records.append(dict(id=r["id"],kind=r["label"],arm=arm,mode=mode,grid=s,**stat,
                        lost_ids=" ".join(str(k+1) for k in sorted(prev-h)),gained_ids=" ".join(str(k+1) for k in sorted(h-prev))))
                    if r["label"]=="Blast":
                        output[arm,s,mode].append(stat)
    summary=[]
    for (arm,s,mode),rs in output.items():
        row=dict(arm=arm,grid=s,mode=mode,**totals(rs))
        summary.append(row)
        if mode in ("filtered","joint"):
            print(*(row[k] for k in ("arm","grid","mode","iou","bf","splits","merges","unmatched","small_hits","lost","photo_lost")))
    save("development.csv",summary)
    save("development_photos.csv",records)
    save("development_timing.csv",times)
    print("Elapsed across 120 variant calls",sum(t["elapsed_seconds"] for t in times))


if __name__=="__main__":
    run()
