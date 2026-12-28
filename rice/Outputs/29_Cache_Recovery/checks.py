"""Recompute 68 regression outputs and 28 known held-out predictions without retraining."""
from recovery import *
def dev():
    train=folder(17)/"Training"
    sys.path.insert(0,str(train))
    import train_head as t
    t.torch.set_num_threads(3)
    val=t.setup()
    y=t.validate(t.load(),val)
    baseline,ref=t.metrics({j:v["teacher"] for j,v in val.items()},val)
    score,_=t.metrics(y,val,ref)
    assert baseline==meta(train/"logs/teacher.json")
    assert all(meta(train/"locked.json")[k]==v for k,v in score.items())
    p=train/"cache/dev_predictions.npy"
    if not p.exists():
        temp=stage/p.relative_to(out)
        t.np.save(temp,t.np.stack([y[j] for j in t.dev]))
        log(**publish(temp,p))
    assert t.np.array_equal(t.np.load(p),t.np.stack([y[j] for j in t.dev]))
    log(teacher=baseline,locked=score,dev=len(y))

def held():
    sys.path.insert(0,str(folder(20)/"Benchmark"))
    import evaluate20 as e
    s=e.s
    s.torch.set_num_threads(2)
    assert sha(e.ledger)=="3c1f29b95d6e15ae346b40531860ae1eeed770ca08231b81e7d5e4e29af4c34a"
    rows=[r for r in s.read(e.ledger) if r["split"]!="train"]
    controls=s.read(e.dest/"held_controls.csv")
    assert len(rows)==len(controls)==28 and [r["id"] for r in rows]==[r["id"] for r in controls]
    dest=e.dest/"Cache"
    temp=stage/dest.relative_to(out)
    temp.mkdir(parents=True,exist_ok=True)
    proc=s.prepare()
    mod,net=s.runner()
    with s.torch.inference_mode():
        for i in range(0,28,4):
            paths=[e.data_root/q["path"] for q in rows[i:i+4]]
            for p,q in zip(paths,rows[i:i+4]):assert sha(p)==q["sha256"]
            ims=[s.read_rgb(p) for p in paths]
            for q,im,a,c,b in zip(controls[i:i+4],ims,*proc(ims),strict=True):
                assert s.digest(im)==q["rgb_sha"]
                m=s.new_map(im,a,c,net)
                assert all(int(q[k])==v for k,v in e.predict(im,a,c,b,m,mod).items())
                path=dest/(q["id"]+".npz")
                assert path.parent==dest
                if path.exists():
                    assert sha(path)==q["cache"]
                    continue
                p=temp/path.name
                s.np.savez(p,a=a,c=c,b=b,m=m)
                log(**publish(p,path,q["cache"]))
    log(held=28)
if __name__=="__main__":
    {"dev":dev,"held":held}[sys.argv[1]]()

