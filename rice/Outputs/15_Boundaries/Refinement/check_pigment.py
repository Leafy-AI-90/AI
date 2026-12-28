"""Safety check using only labelled training and development photos, before frame guards."""
from dev_data import *
from pigment import pigment
import hashlib


def source():
    old=OUT/"13_Hard_Negatives/Training/cache"
    base=read(old/"train.csv")
    rows=read(HERE.parent/"Training/logs/train.csv")
    assert base==rows[:391] and len(rows)==477
    meta=[r for p in ["04_Models/encoder/training.csv","10_Round2/approved.csv",
                     "12_Augmentation/Healthy/train.csv","14_Encoder/Healthy/train.csv",
                     "14_Encoder/Healthy/train_extra.csv"] for r in read(OUT/p)]
    pred=np.load(old/"train_teacher.npy", mmap_mode="r")
    extra=np.load(HERE.parent/"Training/cache/extra_teacher.npy",mmap_mode="r")
    with zipfile.ZipFile(Path.home()/"Downloads/Rice_handoff.zip") as z:
        for j,(r,m) in enumerate(zip(rows,meta,strict=True)):
            assert r["id"]==m["id"]
            a=pred[j] if j<391 else extra[j-391]
            if policy.regions(policy.project(a,128)>=.90)[1][1:].max(initial=0)<8:
                continue
            photo=m["photo"]
            data=z.read("Rice_handoff/"+photo) if j<164 else (OUT/photo).read_bytes()
            assert hashlib.sha256(data).hexdigest()==r["sha"]
            yield "train",r["id"],r["kind"],m["source"],Image.open(io.BytesIO(data)).convert("RGB"),a
    for r,im,a,c,y in dev():
        if policy.regions(policy.project(a,128)>=.90)[1][1:].max(initial=0)>=8:
            yield "dev",r["id"],r["label"],r["source"],im,a


if __name__=="__main__":
    rows=[]
    for split,uid,kind,src,im,a in source():
        p=policy.project(a,128)
        evidence=pigment(im,p>=.90)
        record=dict(split=split,id=uid,kind=kind,source=src,valid=bool(evidence),peak=float(p.max()))
        for name in ("area","shade","pigment","dark","shadow","green","bright","warm"):
            fn=min if name in ("shade","green","bright") else max
            record[name]=fn((r[name] for r in evidence),default=0)
        rows.append(record)
    save("pigment_checks.csv",rows)
    print(len(rows))
    for kind in ("Healthy","Blast","approved"):
        found=[r for r in rows if r["kind"]==kind and r["valid"]]
        print(kind,len(found))
        for r in sorted(found,key=lambda r:r["pigment"]+r["dark"])[:10]:
            print(r["id"],*(round(r[k],3) for k in list(r)[5:]))
