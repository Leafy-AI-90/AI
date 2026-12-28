"""Reconstruct all three original frozen-encoder caches and verify source and split records."""
from recovery import *
def run():
    a,b,c=[folder(i)/"Training" for i in (13,15,17)]
    x,y,z=[stage/p.relative_to(out) for p in (a,b,c)]
    # A prior successful stage may share NTFS file IDs with the restored caches.
    # Never write through those links when rerunning or resuming after interruption.
    if all((d/"published.json").exists() for d in (x,z)):
        for d in x,z:
            for entry in meta(d/"published.json"):
                destination=out/entry["path"]
                publish(stage/entry["path"],destination,entry["sha256"])
        log(rechecked=528)
        return
    for d in x,y,z:
        (d/"cache").mkdir(exist_ok=True,parents=True)
        (d/"logs").mkdir(exist_ok=True)
    if any(p.stat().st_nlink>1 for d in (x,y,z) for p in (d/"cache").glob("*.np*")):
        rebuild=stage/f"rebuild-{os.getpid()}"
        x,y,z=[rebuild/p.relative_to(out) for p in (a,b,c)]
        for d in x,y,z:
            (d/"cache").mkdir(parents=True)
            (d/"logs").mkdir()
    fit=load(b/"prepare.py")
    fit.torch.set_num_threads(3)
    if not (x/"published.json").exists():
        fit.core.cache=fit.cache=x/"cache"
        fit.cache15=y/"cache"
        fit.logs=y/"logs"
        enc,head=fit.readmodel(fit.weights)
        train,dev=fit.core.data()
        for name in ("train.csv","dev.csv"):assert fit.read(fit.cache/name)==fit.read(a/"cache"/name)
        fit.core.generate(enc,head,dev,"dev")
        fit.core.generate(enc,head,train,"train")
        fit.setup()
        entries=[]
        for src,dst in ((x,a),(y,b)):
            for p in (src/"cache").glob("*.json"):assert meta(p)==meta(dst/"cache"/p.name)
            for p in (src/"logs").glob("*.csv"):assert fit.read(p)==fit.read(dst/"logs"/p.name)
            for p in sorted((src/"cache").glob("*.npy")):
                arr=fit.np.load(p,mmap_mode="r")
                assert all(fit.np.isfinite(row).all() for row in arr)
                entries.append(publish(p,dst/"cache"/p.name))
        assert len(entries)==21
        (x/"published.json").write_text(json.dumps(entries,indent=2))
        log(tensors=len(entries))
    prep=load(c/"prepare.py")
    prep.cache=z/"cache"
    prep.logs=z/"logs"
    prep.run()
    for name in ("roster.csv","dev.csv"):assert prep.read(prep.logs/name)==prep.read(c/"logs"/name)
    entries=[]
    for i in range(507):
        p=prep.cache/f"{i:03d}.npz"
        with prep.np.load(p) as pack:
            assert set(pack.files)=={"rgb","mark","clear","target","teacher"}
            assert pack["teacher"].shape==pack["target"].shape==(512,512)
            assert pack["rgb"].shape[:2]==pack["mark"].shape==pack["clear"].shape
        entries.append(publish(p,c/"cache"/p.name))
    (z/"published.json").write_text(json.dumps(entries,indent=2))
    log(training=len(entries))
if __name__=="__main__":run()

