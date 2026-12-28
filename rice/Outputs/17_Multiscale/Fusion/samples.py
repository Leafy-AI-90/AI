"""Use training images or development masks, never the comparative evaluation cohorts."""
from pathlib import Path
import csv, hashlib, io, json, sys, zipfile
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import label

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]
CACHE = OUT/"13_Hard_Negatives/Training/cache"
EXTRA = OUT/"15_Boundaries/Training"
N = np.ones((3,3),bool)

def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def save(name, rows):
    with (HERE/name).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def training(allow=None):
    rows=read(EXTRA/"logs/train.csv")
    meta=(read(OUT/"04_Models/encoder/training.csv")+read(OUT/"10_Round2/approved.csv")
          +read(EXTRA/"logs/healthy.csv"))
    assert len(rows)==477 and len(meta)==477
    a=np.load(CACHE/"train_teacher.npy",mmap_mode="r")
    extra=np.load(EXTRA/"cache/extra_teacher.npy",mmap_mode="r")
    targets=np.load(CACHE/"targets.npy",mmap_mode="r")
    with zipfile.ZipFile(Path.home()/"Downloads/Rice_handoff.zip") as z:
        for j,(r,m) in enumerate(zip(rows,meta,strict=True)):
            assert r["id"]==m["id"]
            p=a[j] if j<391 else extra[j-391]
            if allow and not allow(r,p):
                continue
            data=z.read("Rice_handoff/"+m["photo"]) if j<164 else (OUT/m["photo"]).read_bytes()
            assert hashlib.sha256(data).hexdigest()==r["sha"]
            im=Image.open(io.BytesIO(data))
            if m.get("pool")=="extra":
                im=ImageOps.exif_transpose(im)
            y=targets[j].astype(bool) if r["kind"] in ("Blast","approved") else None
            yield dict(**r,source=m["source"]),im,p,y

def selected():
    rows=[]
    for r,im,a,y in training(lambda r,p:r["kind"] in ("Blast","approved")):
        ids,n=label(y,N)
        sizes=np.bincount(ids.ravel())[1:]
        rows.append(dict(id=r["id"],source=r["source"],kind=r["kind"],width=im.width,height=im.height,
                         high=int(min(im.size)>=1024),regions=n,small=int((sizes<512).sum()),tiny=int((sizes<=64).sum())))
    save("training_axes.csv",rows)
    for row in rows:
        if row["high"] and row["small"]:
            print(row)
if __name__=="__main__":
    selected()
