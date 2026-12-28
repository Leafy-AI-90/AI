"""Measure local pigment and shade around all alert candidates."""
import numpy as np
from scipy.ndimage import binary_dilation, label, find_objects
from PIL import Image

N = np.ones((3,3),bool)


def pigment(im,active):
    ids, n = label(active,N)
    big = np.bincount(ids.ravel(),minlength=n+1)>=8
    big[0]=False
    if not big.any():
        return []
    img = np.asarray(im.convert("RGB").resize((512,512), Image.Resampling.BICUBIC), dtype=np.int16)
    rows = []
    for j, box in enumerate(find_objects(ids),1):
        if not big[j]:
            continue
        sl = tuple(slice(max(0,v.start-4),min(128,v.stop+4)) for v in box)
        y = (ids[sl]==j)
        roi = y.repeat(4,0).repeat(4,1)
        band = binary_dilation(y,N,iterations=4) & ~binary_dilation(y,N)
        ring = band.repeat(4,0).repeat(4,1)
        r,g,b = img[tuple(slice(v.start*4,v.stop*4) for v in sl)].transpose(2,0,1)
        green=(g>r)&(g>b+12)
        if (ring&green).sum()<32:
            return []
        mid=np.median(g[ring&green])
        def cluster(m):
            c,_=label(m&roi,N)
            return int(np.bincount(c.ravel())[1:].max(initial=0))
        warm=(r>=g-3)&(g>=b)&(r>b+6)
        dark=(g<mid*.75)
        rows.append(dict(area=int(y.sum()),mid=float(mid),shade=float(np.quantile(g[roi],.1)/max(mid,1)),
                         pigment=cluster(warm),dark=cluster(dark),shadow=cluster((g<mid*.85)&(r>=g*.85)),
                         green=float(green[roi].mean()),bright=float(np.median(g[roi])/max(mid,1)),
                         warm=float(np.quantile((r-g)[roi],.98))))
    return rows
