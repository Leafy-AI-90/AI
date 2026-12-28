"""Collect isolated model proposals with independent contextual support."""
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, label, find_objects
from instances import N,boxes


def projected(p,side):
    if side==512: return p
    return .25*(p[1::4,1::4]+p[1::4,2::4]+p[2::4,1::4]+p[2::4,2::4])


def proposals(im,score,exclude,a,c,new=None):
    side=len(exclude)
    field=projected(score,side)
    ids,n=label(field>=.90,N)
    area=np.bincount(ids.ravel(),minlength=n+1)
    valid=(area>=(8 if side==512 else 1)) & (area<(512 if side==512 else 32))
    valid[np.unique(ids[binary_dilation(exclude,N)])]=False
    valid[0]=False
    if not valid.any():
        return
    rgb=np.asarray(im.convert("RGB").resize((512,512),Image.Resampling.BICUBIC),np.float32)
    step=512//side
    for k,box in enumerate(find_objects(ids),1):
        if not valid[k]:
            continue
        mask=ids[box]==k
        region=boxes(box,6//step+1,side)
        local=tuple(slice(v.start*step,v.stop*step) for v in region)
        z=score[local]
        target=(ids[region]==k).repeat(step,0).repeat(step,1)
        grown=(z>=.90)&target
        if grown.sum()<4:
            continue
        ring=binary_dilation(target,N,iterations=5)&~binary_dilation(target,N)
        if not ring.any():
            continue
        r,g,b=rgb[local].transpose(2,0,1)
        red=(r-g)
        warm=float(np.mean((red>=0)&(r>b+5)&grown)*grown.size/grown.sum())
        contrast=float(red[grown].mean()-red[ring].mean())
        shade=float(g[ring].mean()-g[grown].mean())
        lum=float(g[grown].mean())
        ys,xs=np.nonzero(grown)
        yy=ys+local[0].start
        xx=xs+local[1].start
        support=float(a[yy,xx].max())
        context=float(c[yy//2,xx//2].max())
        student=float(new[yy,xx].max()) if new is not None else 0.
        f=dict(area=int(area[k]),native=int(grown.sum()),peak=float(z[grown].max()),
               mean=float(z[grown].mean()),prior=support,context=context,learned=student,
               warm=warm,contrast=contrast,shade=shade,lum=lum,
               compact=float(mask.mean()))
        yield box,mask,f

def quality(f,source):
    """An ordering for sparse proposals, not a calibrated confidence."""
    if f["compact"]<.30 or f["peak"]<.95 or f["lum"]<18:
        return None
    if source=="detail":
        if f["contrast"]<15 or max(f["prior"],f["context"])<.08:
            return None
        if f["shade"]<8 and f["warm"]<.45:
            return None
        support=max(f["prior"],f["context"],f["learned"])
    else:
        # Learned M derives from A, so require agreement with context or tile.
        if f["context"]<.65 and f["tile"]<.75:
            return None
        if f["contrast"]<12 or f["prior"]<.35:
            return None
        support=max(f["context"],f["tile"])
    return (f["peak"]+.05*min(f["contrast"]/40.,1)+.04*f["compact"]
            +.04*np.clip(f["shade"]/35.,-.5,1)+.05*support)


def additions(im,a,c,new,zoom,exclude,source):
    score=zoom if source=="detail" else new
    if score is None:
        return []
    candidates=[]
    for box,mask,f in proposals(im,score,exclude,a,c,new):
        if source=="learned":
            f["tile"]=float(projected(zoom,len(exclude))[box][mask].max()) if zoom is not None else 0.
        value=quality(f,source)
        if value is not None:
            candidates.append((value,box,mask))
    return sorted(candidates,key=lambda x:-x[0])


def attach(result,ranked,limit):
    result=result.copy()
    forbidden=binary_dilation(result,N)
    added=0
    for _,box,mask in ranked:
        if (forbidden[box]&mask).any():
            continue
        result[box]|=mask
        expanded=boxes(box,1,len(result))
        forbidden[expanded]|=binary_dilation(result[expanded],N)
        added+=1
        if added>=limit:
            break
    return result
