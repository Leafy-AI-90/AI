"""Post-lock orientation correction for the pre-guard pigment audit only."""
from collections import Counter
from PIL import ImageOps
from check_pigment import source
from dev_data import HERE, OUT, Image, policy, read, save
from refine import veto
from pigment import pigment
import json,hashlib


def run():
    locked=json.loads((HERE/"locked.json").read_text())
    for name,h in locked["sha256"].items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==h
    training=read(HERE.parent/"Training/logs/healthy.csv")
    extra={r["id"]:r for r in training if r["pool"]=="extra"}
    assert len(extra)==32
    original={r["id"]:r for r in read(HERE/"pigment_checks.csv")}
    count=Counter()
    records=[]
    for split,uid,kind,src,im,a in source():
        prob=policy.project(a,128)
        prior=veto(im,prob)
        orientation=1
        if uid in extra:
            with Image.open(OUT/extra[uid]["photo"]) as photo:
                orientation=photo.getexif().get(274,1)
                im=ImageOps.exif_transpose(photo).convert("RGB")
        current=veto(im,prob)
        key="_".join([split,kind,src])
        count[key]+=1
        if current:
            count[key+"_veto"]+=1
            assert kind in ("Healthy","Brownspot")
        evidence=pigment(im,prob>=.90)
        record=dict(split=split,id=uid,kind=kind,source=src,valid=bool(evidence),peak=float(prob.max()),
            extra_exif=orientation,prior=int(prior),aligned=int(current))
        for name in ("area","shade","pigment","dark","shadow","green","bright","warm"):
            fn=min if name in ("shade","green","bright") else max
            record[name]=fn((r[name] for r in evidence),default=0)
        if orientation==1:
            assert all(str(record[k])==v for k,v in original[uid].items())
        else:
            print(uid,original[uid],record)
        records.append(record)
    assert len(records)==len(original)==227
    save("pigment_aligned.csv",records)
    print(dict(count))
    (HERE/"pigment_aligned.json").write_text(json.dumps(dict(count),indent=2))

if __name__=="__main__":
    run()
