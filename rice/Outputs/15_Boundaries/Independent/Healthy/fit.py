"""Fit only on cached train channels and A probabilities. No benchmark input."""
import csv
import hashlib
import json
import sys
from collections import Counter

import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupKFold

import veto as v
from veto import HERE,np

OUT = HERE.parents[2]
TRAIN = OUT/'15_Boundaries/Training'
CACHE = OUT/'13_Hard_Negatives/Training/cache'
SEED = 1541
FOLDS = 5
TREES = 80
DEPTH = 6


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def data():
    paths = [TRAIN/"logs/train.csv", CACHE/"dev.csv", OUT/"04_Models/encoder/training.csv"]
    rows,dev,initial = map(read,paths)
    assert len(rows)==477 and len(dev)==30 and len(initial)==164
    assert [r["sha"] for r in rows[:164]] == [r["sha"] for r in initial]
    assert len({r["sha"] for r in rows+dev})==507
    assert read(CACHE/"train.csv")==rows[:391]
    assert [r["sha256"] for r in read(TRAIN/"logs/healthy.csv")]==[r["sha"] for r in rows[259:]]
    assert Counter(r["kind"] for r in rows)==dict(Blast=71,approved=95,Brownspot=93,Healthy=218)
    sha=digest(OUT/"12_Augmentation/Training/A/model.safetensors")
    def cache(group):
        folder = TRAIN/"cache" if group=="extra" else CACHE
        path=folder/(group+"_ready.json")
        assert json.loads(path.read_text())["encoder_sha"]==sha
        return (np.load(folder/(group+suffix+".npy"),mmap_mode="r") for suffix in ["_teacher","0"])
    a0,x0=cache('train')
    a1,x1=cache('extra')
    ad,xd=cache('dev')
    y=np.load(CACHE/"targets.npy",mmap_mode="r")
    records=[]
    for i,r in enumerate(rows+dev):
        if i<391:
            a,x=a0[i],x0[i]
        elif i<477:
            a,x=a1[i-391],x1[i-391]
        else:
            a,x=ad[i-477],xd[i-477]
        p=v.project(a)
        ids,counts=v.components(p)
        positive=r["kind"] in ("Blast","approved")
        if positive and i<477:
            target=y[i].reshape(128,4,128,4).max((1,3))>0
            assert int(y[i].sum())==int(r["mark_pixels"])
        # Inverse ImageNet normalization and pixel_unshuffle, rounded to a
        # quarter byte so the average of four original uint8 pixels is exact.
        rgb=x.reshape(3,2,2,128,128).transpose(3,1,4,2,0).reshape(256,256,3)
        rgb=np.rint((rgb*[.229,.224,.225]+[.485,.456,.406])*1020)/4
        group=initial[i]["group"] if i<164 else i
        eligible=v.eligible(p,counts)
        features=[];labels=[]
        if r["kind"]!="Brownspot":
            for k,feat in v.features(rgb,p,ids,counts):
                assert feat is not None and np.isfinite(feat).all()
                features.append(feat)
                if i<477 and (not positive or np.any((ids==k)&target)):
                    labels.append(len(features)-1)
        records.append(dict(group=str(group),active=counts.max()>=8,eligible=eligible,
                            pos=positive,kind=r["kind"],X=features,keep=labels))
    return records,dict(a=sha,**{f.name:digest(f) for f in paths})


def pack(clf):
    trees=np.zeros((TREES,2**(DEPTH+1)-1,5),np.float64)
    for j,est in enumerate(clf.estimators_):
        t=est.tree_
        z=t.value[:,0]
        trees[j,:t.node_count]=np.stack([t.feature,t.threshold,t.children_left,t.children_right,z[:,1]/z.sum(1)],1)
    return trees


def fit():
    assert not (HERE/"manifest.json").exists()
    records,inputs=data()
    fitrows=[r for r in records[:477] if r["kind"]!="Brownspot"]
    models=[]
    cv=GroupKFold(n_splits=FOLDS,shuffle=True,random_state=SEED)
    for f,(train,test) in enumerate(cv.split(fitrows,groups=[r["group"] for r in fitrows])):
        X=[];Y=[];W=[]
        for idx in train:
            r=fitrows[idx]
            for j in r["keep"]:
                X.append(r["X"][j])
                Y.append(int(r["pos"]))
                W.append(len(r["keep"])**-.5)
        clf=ExtraTreesClassifier(n_estimators=TREES,max_depth=DEPTH,min_samples_leaf=5,max_features="sqrt",random_state=SEED+f,n_jobs=1)
        W=np.asarray(W)/np.bincount(Y,weights=W)[Y]
        clf.fit(X,Y,sample_weight=W)
        trees=pack(clf)
        models.append(trees)
        for idx in test:
            r=fitrows[idx]
            if not r["eligible"]:continue
            q=clf.predict_proba(r["X"])[:,1]
            assert np.allclose(q,[v.region_scores(trees,x).mean() for x in r["X"]],atol=1e-9)
            r["oof"]=max(q)
            if r["pos"]:
                r["overlap"]=max((q[j] for j in r["keep"]),default=max(q))
    trees=np.concatenate(models,axis=0)
    for r in records:
        if r["kind"]!="Brownspot" and r["eligible"]:
            q=[v.region_scores(trees,x).mean() for x in r["X"]]
            r["score"]=max(q)
    candidates=[r for r in fitrows if r["eligible"]]
    floor=min(r["overlap"] for r in candidates if r["pos"])
    cutoff=min(.35,float(floor)-.10)
    print("OOF floor",floor,"cutoff",cutoff)
    for k in ("Blast","approved","Healthy"):
        subset=[r for r in fitrows if r["kind"]==k]
        print(k,"active",sum(r["active"] for r in subset),"eligible",sum(r["eligible"] for r in subset))
        print("OOF, full",[(round(float(r["oof"]),3), round(float(r["score"]),3)) for r in subset if r["eligible"]])
    info=dict()
    for k,subset in [("train",fitrows),("dev",records[477:])]:
        for pos in [True,False]:
            g=[r for r in subset if r["pos"]==pos and r["kind"]!="Brownspot"]
            if not g:continue
            chosen=[r for r in g if r["eligible"]]
            reject=sum(r["score"]<cutoff for r in chosen)
            count=dict(n=len(g),raw_alerts=int(sum(r["active"] for r in g)),eligible=len(chosen),rejected=int(reject))
            if k=="train":
                count.update(oof_rejected=int(sum(r["oof"]<cutoff for r in chosen)),
                             fitted_regions=sum(len(r["keep"]) for r in g))
            info[k+("_positive" if pos else "_healthy")]=count
            if pos:
                assert not reject and not count.get("oof_rejected")
    print(info)
    assert cutoff>0
    if "--lock" in sys.argv:
        np.savez_compressed(HERE/"forest.npz",trees=trees)
        lock=dict(algorithm="Five grouped folds of shallow randomized trees on local texture and A spatial support",
                  inputs=inputs,cutoff=cutoff,positive_oof_floor=float(floor),training=info,
                  cutoff_rule="min(0.35, lowest eligible positive photo OOF marked-region max minus 0.10); use all regions if no marks overlap",
                  sklearn=sklearn.__version__,numpy=np.__version__,seed=SEED,folds=FOLDS,trees_per_fold=TREES,
                  max_depth=DEPTH,sha256={name:digest(HERE/name) for name in ["fit.py","veto.py","forest.npz"]})
        with (HERE/"manifest.json").open("x",encoding="utf-8") as handle:
            json.dump(lock,handle,indent=2)
        print("manifest",digest(HERE/"manifest.json"))


if __name__=="__main__":
    fit()
