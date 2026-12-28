from inventory import *
with open("manifest.csv",encoding="utf8") as f: rows=list(csv.DictReader(f))
assert len(rows)==len(set(r["compact_sha256"] for r in rows))==513
count=positive=negative=0
for r in rows:
    assert sha(Path(r["image"]).read_bytes())==r["compact_sha256"]
    if r["status"]=="hold":
        assert not r["mask"] and not r["valid"]
        continue
    assert r["status"]=="partial_visual_trace"
    count+=1
    for key in ["mask","valid"]:
        assert sha(Path(r[key]).read_bytes())==r[key+"_sha256"]
    p,v=[np.array(Image.open(r[key])) for key in ["mask","valid"]]
    assert p.shape==v.shape==(int(r["height"]),int(r["width"]))
    assert set(np.unique(p))==set(np.unique(v))=={0,255}
    assert not (p>v).any()
    assert np.sum(p>0)==int(r["positive_px"])>0
    assert np.sum(v>p)==int(r["negative_px"])>0
    positive+=np.sum(p>0)
    negative+=np.sum(v>p)
assert (count,positive,negative)==(45,38825,38694)
print("Verified",len(rows),"photos",count,"pairs",positive,"spot pixels",negative,"clear")

with open("review/manifest_first25.csv",encoding="utf8") as f: old=[r for r in csv.DictReader(f) if r["mask"]]
assert len(old)==25
for r in old: assert r in rows
print("All initial 25 rows unchanged")

