"""Local, region-level evidence for abstaining from an existing alert."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json

import numpy as np
from PIL import Image
from scipy.ndimage import label, find_objects, binary_dilation, gaussian_filter

HERE = Path(__file__).resolve().parent
N = np.ones((3,3), bool)


def project(a):
    return (a[1::4,1::4]+a[1::4,2::4]+a[2::4,1::4]+a[2::4,2::4])*.25


def pooled_rgb(im):
    # Match the 2x2 pooled RGB from the feature-cache input.
    x = np.asarray(im.convert("RGB").resize((512,512), Image.Resampling.BICUBIC), np.float32)
    return x.reshape(256,2,256,2,3).mean((1,3))


def region_features(rgb, p, region, box):
    # Compute all moments relative to a local reference within 8 px at 256.
    sl = tuple(slice(max(0,b.start-5), min(128,b.stop+5)) for b in box)
    sl2 = tuple(slice(s.start*2,s.stop*2) for s in sl)
    patch = rgb[sl2].astype(np.float64)
    core = np.repeat(np.repeat(region[sl],2,0),2,1)
    inner = binary_dilation(core,N,iterations=2)
    shell = binary_dilation(inner,N,iterations=6) & ~inner
    if shell.sum() < 32:
        return None
    r,g,b = np.moveaxis(patch,2,0)
    lum = (.25*r+.5*g+.25*b)
    # Local opponent channels normalized to cancel common exposure changes.
    fields = [lum, 100*(r-g)/(lum+20), 100*(g-b)/(lum+20)]
    feat = []
    for field in fields:
        u,v = field[core],field[shell]
        s = 2+v.std()
        feat += [(u.mean()-v.mean())/s, (u.std()+2)/s,
                 (np.quantile(u,.9)-np.quantile(v,.9))/s,
                 (np.quantile(u,.1)-np.quantile(v,.1))/s]
        hi = np.abs(field-gaussian_filter(field,1.3))
        feat += [(hi[core].mean()+1)/(hi[shell].mean()+1)]
        # Tensor anisotropy decreases where texture disrupts parallel venation.
        dy,dx = np.gradient(gaussian_filter(field,.8))
        def tensor(zone):
            x,y = dx[zone],dy[zone]
            energy = np.mean(x*x+y*y)
            coherence = np.hypot(np.mean(x*x-y*y),2*np.mean(x*y))/(energy+.1)
            return energy,coherence
        a,c = tensor(inner)
        b,d = tensor(shell)
        feat += [np.log((a+1)/(b+1)),c-d]
    support = p[sl][region[sl]]
    band = binary_dilation(region[sl],N,iterations=2) & ~region[sl]
    skirt = p[sl][band]
    feat += [support.mean(),support.std(),np.quantile(support,.85),
             skirt.mean(),skirt.std(),(skirt>=.65).mean()]
    return np.asarray(feat, np.float32)


def components(p):
    ids,n = label(p>=.90, N)
    counts = np.bincount(ids.ravel(), minlength=n+1)
    counts[0] = 0
    return ids,counts


def eligible(p,counts):
    # Preserve large, strongly saturated or extensive evidence unconditionally.
    return 8 <= counts.max() < 48 and counts.sum() <= 64 and p.max() < .999


@lru_cache(maxsize=1)
def load():
    lock = json.loads((HERE/"manifest.json").read_text(encoding="utf-8"))
    f = HERE/"forest.npz"
    if hashlib.sha256(f.read_bytes()).hexdigest() != lock["sha256"][f.name]:
        raise ValueError("Unverified forest")
    with np.load(f,allow_pickle=False) as data:
        return data["trees"], lock["cutoff"]


def region_scores(trees,x):
    # Columns are split feature, threshold, left child, right child, positive rate.
    rows = np.arange(len(trees))
    node = np.zeros(len(rows),np.int32)
    while True:
        cur = trees[rows,node]
        split = cur[:,0].astype(np.int32)
        active = split>=0
        if not active.any():
            return cur[:,4]
        child = np.where(x[split[active]]<=cur[active,1],cur[active,2],cur[active,3])
        node[active] = child


def features(rgb,p,ids,counts):
    for k,box in enumerate(find_objects(ids),1):
        if 2<=counts[k]<48 or (counts[k]==1 and p[box].max()>=.95):
            yield k,region_features(rgb,p,ids==k,box)


def veto(im,a,c,new=None,base=None):
    """True clears both grids only for low-risk A_filtered alerts."""
    if base is None:
        from infer import filtered
        base = filtered(a,c,im,128)[0]
    if np.count_nonzero(base)<8 or components(np.asarray(base,bool))[1].max()<8:
        return False
    p = project(a)
    ids,counts = components(p)
    if not eligible(p,counts) or np.any(base & (ids==0)):
        return False
    trees,cutoff = load()
    seen = False
    for k,x in features(pooled_rgb(im),p,ids,counts):
        if x is None or not np.isfinite(x).all():
            return False
        if region_scores(trees,x).mean() >= cutoff:
            return False
        seen = True
    return seen
