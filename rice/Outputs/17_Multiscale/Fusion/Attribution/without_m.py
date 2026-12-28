"""Post-lock attribution. Drop M from candidate generation and ranking, no retuning."""
import sys, json, csv, time
from pathlib import Path
import numpy as np
from PIL import Image
folder=Path(__file__).resolve().parent
fusiondir=folder.parent
base=fusiondir.parent
bench=base/"Benchmark"
sys.path[:0]=[str(bench),str(fusiondir)]
import map17 as ref
import fusion
from metrics15 import measure


def save(name,rows):
    with (folder/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def run():
    st=time.monotonic()
    frozen=ref.jsonfile(fusiondir/"frozen.json")
    for k,h in frozen["sha256"].items():
        assert ref.sha(fusiondir/k)==h
    ids,a,c,b=ref.openmaps("benchmark")
    rows,load=ref.data("benchmark")
    zp=ref.old/"Augmentation/Maps/zoom_benchmark.npy"
    meta=ref.jsonfile(zp.with_suffix(".json"))
    assert meta["ids"]==ids and ref.sha(zp)==meta["map_sha"]
    zoom=np.load(zp,mmap_mode="r")
    old={}
    for k in ("detail","fusion","joint"):
        for n in (128,512):
            with np.load(bench/"Masks"/f"{k}_{n}.npz") as f:
                assert list(f["ids"])==ids
                old[k,n]=f["pred"]
    d=ref.ds()
    changes=[];measures=[]
    for j,r in enumerate(rows):
        im=load(r)
        _,truth=d.pair(r)
        for n in (128,512):
            now=fusion.variants(im,a[j],c[j],b[j],None,n,zoom[j])
            assert np.array_equal(now["detail"],now["fusion"])
            p=now["joint"]
            z=old["joint",n][j]
            detail=old["detail",n][j]
            y=np.asarray(truth.resize((n,n),Image.Resampling.NEAREST))>127
            previous,targets,_,_=measure(y,z,n)
            current,fresh,_,_=measure(y,p,n)
            changed=int((z!=p).sum())
            lost=sum(x["matched"] and not u["matched"] for x,u in zip(targets,fresh))
            gained=sum(u["matched"] and not x["matched"] for x,u in zip(targets,fresh))
            changes.append(dict(id=ids[j],label=r["label"],grid=n,pixel_changes=changed,
                 rank_only_changes=int((detail!=now["detail"]).sum()),
                 proposal_changes=int((old["fusion",n][j]!=detail).sum()),
                 lost=lost,gained=gained,prior_pixels=int(z.sum()),current_pixels=int(p.sum())))
            for k,m in [("joint",previous),("without_M",current)]:
                measures.append(dict(id=ids[j],label=r["label"],grid=n,model=k,**m))
    save("mask_changes.csv",changes)
    summary=[]
    for n in (128,512):
        for k in ("joint","without_M"):
            part=[r for r in measures if r["model"]==k and r["grid"]==n]
            assert len(part)==48
            rr=[r for r in part if r["label"]=="Blast"]
            assert len(rr)==30
            def total(key):return sum(r[key] for r in rr)
            p=total("pred_near")/total("pred_edge")
            r=total("ref_near")/total("ref_edge")
            summary.append(dict(grid=n,model=k,**{f:total(f) for f in ("matched","small","tiny","unmatched","splits","merges","one")},
                iou=total("tp")/(total("tp")+total("fp")+total("fn")),edge_f1=2*p*r/(p+r),
                brown_pixels=sum(u["tp"] for u in part if u["label"]=="Brownspot")))
    print(summary,flush=True)
    save("metrics.csv",summary)
    ids,a,c,b=ref.openmaps("screen")
    rows,load=ref.data("screen")
    controls={r["id"]:r for r in ref.read(bench/"inputs.csv") if r["group"]=="screen"}
    decisions=[]
    for j,r in enumerate(rows):
        key=ids[j]
        item=controls[key]
        # Earlier negatives cannot be promoted by the joint rule. Veto logic
        # runs exclusively on previously active A_filtered alerts.
        if int(item["A_filtered"]):
            flags=fusion.screen_flags(load(r),a[j],c[j],None,None)
            assert flags["separate"]
            active=int(flags["joint"])
        else:
            active=0
        decisions.append(dict(id=key,label=item["label"],without_M=active))
    orig={r["id"]:r for r in ref.read(bench/"photos.csv") if r["model"]=="joint"}
    assert set(orig)==set(ids)
    for item in decisions:
        row=orig[item["id"]]
        item["joint"]=int(row["flag"])
        assert item["joint"]==item["without_M"]
    save("screen.csv",decisions)
    result=dict(seconds=round(time.monotonic()-st,3),screen_changes=0,
        screen={k:sum(d["joint"] for d in decisions if d["label"]==k) for k in ("Blast","Healthy")},
        rank_only_changes=sum(d["rank_only_changes"] for d in changes),mask_changes=sum(d["pixel_changes"] for d in changes))
    print(result)
    (folder/"result.json").write_text(json.dumps(result,indent=2))

if __name__=="__main__":run()
