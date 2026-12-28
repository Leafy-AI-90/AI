"""Evidence of bright or weakly textured non-blade background at an alert."""
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import binary_dilation, label, find_objects, uniform_filter
from PIL import Image

HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/"15_Boundaries/Independent"
from tiles import candidate
candidate.modules()
import veto as forest

N=np.ones((3,3),bool)


def evidence(im,a,c):
    p=forest.project(a)
    ids,counts=forest.components(p)
    if counts.max()<8 or counts.max()>=64 or counts.sum()>96 or p.max()>=.9998:
        return None
    trees,_=forest.load()
    rgb=forest.pooled_rgb(im)
    r,g,b=np.moveaxis(rgb,2,0)
    lum=.25*r+.5*g+.25*b
    neutral=np.ptp(rgb,axis=2)
    bg=((neutral<35)&(lum>=150))|((neutral<55)&(lum>=202))
    green=(g>b+10)&(g>r)
    halo=binary_dilation(bg,N,iterations=3)
    q=.25*(c[::2,::2]+c[::2,1::2]+c[1::2,::2]+c[1::2,1::2])
    scores=[]
    for k,feat in forest.features(rgb,p,ids,counts):
        if feat is None or not np.isfinite(feat).all():
            return None
        scores.append(float(forest.region_scores(trees,feat).mean()))
    if not scores:
        return None
    region=(counts>=8)[ids]
    mask=region.repeat(2,0).repeat(2,1)
    shell=binary_dilation(mask,N,iterations=6)&~mask
    size=int(mask.sum())
    if shell.sum()<32:
        return None
    red=(r>=g+4)&(g>=b-4)&(r>b+10)
    dark=lum<np.median(lum[shell&green])*.75 if (shell&green).sum()>=24 else np.ones_like(mask)
    def cluster(m):
        ids,n=label(mask&m,N)
        return int(np.bincount(ids.ravel())[1:].max(initial=0))
    return dict(peak=float(p.max()),largest=int(counts.max()),area=int(counts.sum()),
                forest=max(scores),bg=float(bg[mask].mean()),margin=float(halo[mask].mean()),
                rim=float(bg[shell].mean()),leaf=float(green[shell].mean()),red=cluster(red),
                shadow=cluster(dark),local=float(q[binary_dilation(region,N)].max()),context=float(q.max()))

def reject(x):
    """Require coincident foliage, neutral background and low lesion support."""
    return bool(x and x["forest"]<.46 and x["largest"]<48 and x["area"]<=64
        and x["margin"]>=.50 and x["bg"]>=.10 and x["rim"]>=.08
        and x["leaf"]>=.10 and x["red"]<=10 and x["local"]<.95)


def decision(im,a,c,base):
    existing=forest.veto(im,a,c,base=base)
    return bool(existing or reject(evidence(im,a,c)))
