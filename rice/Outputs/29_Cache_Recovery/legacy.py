"""Recover locked encoder and augmentation comparisons with the original batch sizes."""
from recover_native import *
from common15 import res
import cache15

@torch.inference_mode()
def infer(keys,threads=3):
    modules={i:load(folder(i)/"Benchmark"/filename) for i,filename in [(12,"common.py"),(13,"core13.py"),(14,"core14.py")]}
    torch.set_num_threads(threads)
    heads={}
    enc=None
    weights={}
    for i,tag in keys:
        path,h=modules[i].lock(tag)
        model,heads[i,tag]=s.readmodel(path)
        if enc is None:enc=model
        else:assert all(torch.equal(v,model.state_dict()[k]) for k,v in enc.state_dict().items())
        weights[i,tag]=h
    for group,n,step in [("benchmark",512,4),("screen",128,8)]:
        rows,source=s.e.examples(group)
        ids=[r["id"] for r in rows]
        banks={i:Bank(i,group,{tag:(n,h) for (k,tag),h in weights.items() if k==i},ids) for i in {i for i,t in keys}}
        todo=[(i,tag) for i,tag in keys if tag in banks[i].arrays]
        if not todo:continue
        begin=time.monotonic()
        for j in range(0,len(ids),step):
            x=torch.stack([s.inp(source(r),512) for r in rows[j:j+step]])
            z=cache15.features(enc,x)
            for i,tag in todo:
                banks[i].arrays[tag][j:j+step]=res(heads[i,tag](z).sigmoid(),n)
            if j%80==0:log(models=todo,group=group,count=j+len(x),seconds=round(time.monotonic()-begin,1))
        for obj in banks.values():obj.commit()

def detail():
    # score17.runner imports fusion, whose candidate/live dependency sets four
    # CPU threads. CPU reduction order matters to the historical digest.
    _,m=s.runner()
    assert torch.get_num_threads()==4
    for group in ("benchmark","screen"):
        ids,a,c,b=s.openmaps(group)
        rows,loader=s.data(group)
        d=meta(base(17)/f"M_{group}.json")
        assert d["code"]==sha(folder(17)/"Training/multiscale.py")
        bank=Bank(17,group,{"M":(512,s.candidate_lock())},ids)
        if not bank.arrays:continue
        for j,row in enumerate(rows):
            bank.arrays["M"][j]=s.new_map(loader(row),a[j],c[j],m)
            if j%80==0:log(round=17,model="M",group=group,count=j+1)
        bank.commit()

@torch.inference_mode()
def transform(mode):
    sys.path.insert(0,str(folder(16)/"Augmentation"))
    import zoom,views
    torch.set_num_threads(4 if mode=="zoom" else 6)
    mod=zoom if mode=="zoom" else views
    tmp=stage/base(16).relative_to(out)
    tmp.mkdir(parents=True,exist_ok=True)
    mod.dest=tmp.parent
    mod.outdir=tmp
    tags=["zoom_benchmark"] if mode=="zoom" else [f"{k}_{g}" for g in ("benchmark","screen") for k in ("flip","rot90","mean")]
    todo=[]
    for name in tags:
        path=base(16)/(name+".npy")
        if path.exists():assert sha(path)==meta(path.with_suffix(".json"))["map_sha"]
        else:todo.append(path)
    if not todo:return
    if any(not (tmp/p.name).exists() for p in todo):
        run=tmp/f"views-{os.getpid()}"
        run.mkdir()
        mod.outdir=run
        mod.run()
    for p in todo:
        log(**publish(mod.outdir/p.name,p,meta(p.with_suffix(".json"))["map_sha"]))

if __name__=="__main__":
    for mode in sys.argv[1:]:
        if mode=="frozen":
            infer([(13,k) for k in ("HN","control","HN8","control8")]+[(14,k) for k in ("A","control","control2")])
        elif mode=="detail":detail()
        elif mode in ("views","zoom"):transform(mode)
        else:
            i,tag=mode.split("/")
            threads=meta(base(int(i))/f"{tag}_screen.json")["threads"]
            infer([(int(i),tag)],threads)

