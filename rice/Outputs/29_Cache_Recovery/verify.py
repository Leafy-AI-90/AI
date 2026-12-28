"""Fresh readback of every recovered artifact. Never infer success from a completion marker."""
from recovery import *
import csv,collections
def audit():
    files=[]
    def check(path,expected,kind,basis):
        observed=sha(path) if path.exists() else None
        state="missing" if observed is None else ("match" if observed==expected else "mismatch")
        files.append(dict(path=str(path.relative_to(out)),kind=kind,basis=basis,state=state,
                          expected=expected,actual=observed,bytes=path.stat().st_size if path.exists() else 0))
    original="original SHA-256"
    derived="recovery SHA-256 after semantic checks"
    for i in range(12,18):
        maps=folder(i)/("Augmentation" if i==16 else "")/"Maps"
        for p in sorted(maps.glob("*.json")):
            info=meta(p)
            if "map_sha" in info:check(p.with_suffix(".npy"),info["map_sha"],"maps",original)
    assert len(files)==48
    benchmark=folder(20)/"Benchmark"
    with (benchmark/"held_controls.csv").open(encoding="utf-8-sig") as f:
        held=list(csv.DictReader(f))
    assert len(held)==28
    for r in held:check(benchmark/"Cache"/(r["id"]+".npz"),r["cache"],"held",original)
    for i,n,group in [(13,21,"tensors"),(17,507,"training")]:
        index=stage/folder(i).name/"Training/published.json"
        rows=meta(index)
        assert len(rows)==n
        for r in rows:check(out/r["path"],r["sha256"],group,derived)
    logs=[]
    for f in here.glob("run-*.jsonl"):
        for row in f.read_text().splitlines():
            try:logs.append(json.loads(row))
            except json.JSONDecodeError:continue
    hashes={e["path"]:e["sha256"] for e in logs if "path" in e and "sha256" in e}
    for p in [folder(17)/"Training/cache/dev_predictions.npy"]+[
        folder(10)/f"Maps/{t}_{g}.npy" for t in ("res256","res512") for g in ("benchmark","screen")]:
        check(p,hashes.get(str(p.relative_to(out))),"controls" if p.name.startswith("res") else "development",derived)
    assert len(files)==len(set(f["path"] for f in files))==609
    further=[]
    for name,n in [("round10",5),("Tiny",137),("Tile",50)]:
        index=here/f"{name}_inventory.json"
        if not index.exists():
            further.append(name)
            continue
        rows=meta(index)
        assert len(rows)==n
        for entry in rows:check(out/entry["path"],entry["sha256"],name,derived)
    assert len(files)==len(set(f["path"] for f in files))
    results={group:dict(collections.Counter(f["state"] for f in files if f["kind"]==group)) for group in sorted(set(f["kind"] for f in files))}
    report=dict(local_time=time.strftime("%Y-%m-%d %H:%M:%S"),results=results,
                bytes=sum(x["bytes"] for x in files),sha_reference_counts=dict(collections.Counter(f["basis"] for f in files)),
                augmented_hashes_checked=max((r.get("exposure_hashes_verified",0) for r in logs),default=0),
                supplemental_groups_pending=further,
                incomplete=[f["path"] for f in files if f["state"]!="match"])
    tmp=here/"inventory.tmp"
    with tmp.open("w",newline="",encoding="utf8") as fp:
        w=csv.DictWriter(fp,fieldnames=list(files[0]))
        w.writeheader();w.writerows(files)
    tmp.replace(here/"inventory.csv")
    tmp=here/"status.tmp"
    tmp.write_text(json.dumps(report,indent=2))
    tmp.replace(here/"status.json")
    print(json.dumps(results))
    assert all(f["state"]!="mismatch" for f in files)
    if "--progress" not in sys.argv:
        assert not report["incomplete"] and report["augmented_hashes_checked"]==5268
        if "--all" in sys.argv:assert len(files)==801 and not further
if __name__=="__main__":audit()

