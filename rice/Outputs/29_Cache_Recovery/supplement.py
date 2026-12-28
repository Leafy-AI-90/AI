"""Restore the remaining unindexed round 10 probabilities and round 21 development caches."""
from recovery import *
import csv

def rows(p):
    with p.open(encoding="utf-8-sig") as fp:return list(csv.DictReader(fp))

def previous(name):
    index=here/f"{name}_inventory.json"
    if not index.exists():return False
    for r in meta(index):
        assert sha(out/r["path"])==r["sha256"]
    return True

def finish(name,entries):
    (here/f"{name}_inventory.json").write_text(json.dumps(entries,indent=2))
    log(supplement=name,count=len(entries))

def round10():
    root=folder(10)
    sys.path.insert(0,str(root/"Code"))
    import predict_maps as p,score
    p.torch.set_num_threads(4)
    dest=stage/root.name/"replay"
    for sub in ["Calibration","Benchmark","Maps"]:(dest/sub).mkdir(parents=True,exist_ok=True)
    p.storage=score.M=dest/"Maps"
    score.R=dest
    score.B=dest/"Benchmark"
    targets=[]
    for tag in ["res256","res512","update"]:
        for group in ["dev","benchmark","screen"]:
            name=f"{tag}_{group}.npy"
            src=root/"Maps"/name
            tmp=score.M/name
            if tag=="update" or group=="dev":
                if not tmp.exists() or tmp.stat().st_nlink==1:p.generate(tag,group)
                targets.append((tmp,src))
            elif not tmp.exists():
                os.link(src,tmp)
                shutil.copyfile(src.with_suffix(".json"),tmp.with_suffix(".json"))
            assert meta(src.with_suffix(".json"))==meta(tmp.with_suffix(".json"))
            z=p.np.load(tmp,mmap_mode="r")
            assert z.dtype==p.np.float32 and all(p.np.isfinite(v).all() and v.min()>=0 and v.max()<=1 for v in z)
    score.bench("dev")
    score.bench("benchmark")
    score.screen()
    for sub in ["Calibration","Benchmark"]:
        for f in (dest/sub).glob("*.csv"):
            assert rows(f)==rows(root/sub/f.name),f
    for f in score.B.glob("*.npz"):
        with p.np.load(f) as trial,p.np.load(root/"Benchmark"/f.name) as ref:
            assert all(p.np.array_equal(trial[k],ref[k]) for k in ["ids","pred"]),f
    assert len(targets)==5
    finish("round10",[publish(tmp,src) for tmp,src in targets])

def round21(name):
    src=folder(21)/name
    dest=stage/src.relative_to(out)
    (dest/"cache").mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(src))
    lock=meta(src/"lock.json")
    for file,h in lock.get("sha256",lock).items():assert sha(src/file)==h,file
    if name=="Tiny":
        import prepare_tiny as prep,audit_tiny as audit
        prep.HERE=audit.HERE=dest
        prep.prepare()
        audit.run(True)
        assert rows(dest/"development.csv")==rows(src/"development.csv")
        assert meta(dest/"development.json")==meta(src/"development.json")
        count=137
    else:
        import prepare_tile as prep,check_tile as check
        prep.HERE=check.HERE=dest
        prep.candidate.torch.set_num_threads(4)
        prep.generate()
        check.evaluate()
        def comparable(p):
            report=meta(p/"development.json")
            for row in report["observations"]:row.pop("seconds")
            report["integration"].pop("seconds_incremental")
            return report
        assert comparable(dest)==comparable(src)
        count=50
    files=sorted((dest/"cache").glob("*.npz"))
    assert len(files)==count
    for p in files:
        with prep.np.load(p) as f:
            assert all(prep.np.isfinite(f[k]).all() for k in f.files)
    finish(name,[publish(p,src/"cache"/p.name) for p in files])

if __name__=="__main__":
    import msvcrt
    key=sys.argv[1]
    assert key in ("round10","Tiny","Tile")
    # An independent job can run round 10 while the queue restores round 21.
    # A subsequent checkpoint pass must wait if that same job is still writing.
    with (here/f"{key}.worker").open("a+b") as gate:
        if not gate.tell():gate.write(b"0");gate.flush()
        gate.seek(0)
        while True:
            try:
                msvcrt.locking(gate.fileno(),msvcrt.LK_NBLCK,1)
                break
            except OSError as e:
                if e.errno!=13:raise
                time.sleep(5)
        if not previous(key):
            if key=="round10":round10()
            else:round21(key)
