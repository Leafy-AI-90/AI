"""Read only pre-existing training and development inputs."""
import csv, io, json, sys, zipfile
from pathlib import Path
from PIL import Image
import numpy as np
from scipy.ndimage import label, find_objects, binary_dilation, binary_erosion, binary_fill_holes
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]
sys.path.insert(0, str(OUT / "11_Suppression/Engine"))
from infer import filtered, policy
N = np.ones((3,3), bool)


def read(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (HERE/name).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def dev():
    maps = OUT/"10_Round2/Maps"
    split = [r for r in read(OUT.parent/"RicePilot/Training/split.csv") if r["role"] == "dev"]
    keys = [r["id"] for r in split]
    assert len(keys) == 30
    for n in (512, 256):
        assert json.loads((maps/f"res{n}_dev.json").read_text())["ids"] == keys
    a = np.load(maps/"res512_dev.npy", mmap_mode="r")
    c = np.load(maps/"res256_dev.npy", mmap_mode="r")
    with zipfile.ZipFile(Path.home()/"Downloads/Rice_handoff.zip") as z:
        for j, r in enumerate(split):
            def image(key):
                return Image.open(io.BytesIO(z.read("Rice_handoff/" + r[key])))
            im, y = image("photo").convert("RGB"), image("mask").convert("L")
            yield r, im, a[j], c[j], {s: np.asarray(y.resize((s,s),Image.Resampling.NEAREST)) > 127 for s in (128,512)}


def score(y,p):
    t,n=label(y,N)
    k,m=label(p,N)
    q=np.bincount((t*(m+1)+k).ravel(),minlength=(n+1)*(m+1)).reshape(n+1,m+1)
    ar=q.sum(1)[1:]
    i=q[1:,1:]
    j=i/np.maximum(ar[:,None]+q.sum(0)[None,1:]-i,1)
    u,v=linear_sum_assignment(j,maximize=True)
    hit=u[j[u,v]>=.50]
    tiny=(ar<=4*(len(y)/128)**2)
    small=(ar<32*(len(y)/128)**2)
    ey=y&~binary_erosion(y,N)
    ep=p&~binary_erosion(p,N)
    r=len(y)//128
    a,b=np.ogrid[-r:r+1,-r:r+1]
    disk=a*a+b*b<=r*r
    def count_match(x,z):
        return int(binary_dilation(x,disk)[z].sum())
    return dict(tp=int((y&p).sum()),fp=int((p&~y).sum()),fn=int((y&~p).sum()),ey=int(ey.sum()),ep=int(ep.sum()),
        yp=count_match(ey,ep),py=count_match(ep,ey),targets=n,hits=len(hit),unmatched=m-len(hit),
        splits=int(((i>0).sum(1)>1).sum()),merges=int(((i>0).sum(0)>1).sum()),holes=label(binary_fill_holes(p)&~p)[1],
        small_hits=int(small[hit].sum()),tiny_hits=int(tiny[hit].sum())),set(hit.tolist()),set(np.flatnonzero(small).tolist())


if __name__=="__main__":
    for r,im,a,c,y in dev():
        if r["label"]!="Blast": continue
        s=512
        p=filtered(a,c,im,s)[0]
        M,H,S=score(y[s],p)
        print(r["id"], {k:M[k] for k in ("tp","fp","fn","targets","hits","splits","merges","holes","unmatched")}, "small",len(S&H),len(S))
        t,n=label(y[s],N)
        k,m=label(p,N)
        for j,box in enumerate(find_objects(t),1):
            region=t[box]==j
            col=k[box][region]
            sizes=np.bincount(col,minlength=m+1)[1:]
            if (sizes>0).sum()>1 or (j-1 in S-H):
                print(" target",j,region.sum(),a[box][region].max(),sizes[sizes>0], "pred sizes", np.bincount(k.ravel())[1:][sizes>0])
