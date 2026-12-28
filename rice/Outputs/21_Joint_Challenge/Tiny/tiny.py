"""Adaptive chromatic contours for isolated spots on joint_veto alerts."""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

N=np.ones((3,3),bool)
def geometry(scale):
    a=(np.arange(25*scale)+.5)/scale-12.5
    d2=a[:,None]**2+a[None,:]**2
    return d2<=9,(64<=d2)&(d2<=144)
REGIONS={s:geometry(s) for s in (1,2)}

def contour(rgb,s):
    center,annulus=REGIONS[s]
    r,g,b=rgb.transpose(2,0,1)
    signal=ndi.gaussian_filter(r-1.35*g, .70 if s==1 else .85)
    ring=signal[annulus]
    bg=np.median(ring)
    peak=np.unravel_index(np.argmax(np.where(center,signal,-np.inf)),center.shape)
    z=signal[peak]-bg
    if z<30 or z<4*(np.median(np.abs(ring-bg))+2):
        return
    threshold=bg+z*(.40 if s==1 else .34)
    ids,_=ndi.label(signal>=threshold,N)
    mask=ids==ids[peak]
    if not 12*s*s<=mask.sum()<=100*s*s or np.any(mask[[0,-1],:]) or np.any(mask[:,[0,-1]]):return
    inside=ndi.binary_fill_holes(mask)
    if inside.sum()>100*s*s:return
    return inside

def proposals(im,a,c,q):
    forbidden=ndi.maximum_filter(q,7)
    peaks=(a>=.50)&(a==ndi.maximum_filter(a,7))&~forbidden
    ids,n=ndi.label(peaks,N)
    if not n:return
    centers=ndi.maximum_position(a,ids,np.arange(1,n+1))
    centers=sorted(centers,key=lambda p:-a[p])[:64]
    if not centers:return
    rgb=[np.asarray(im.resize((s,s),Image.Resampling.BICUBIC),np.float32) for s in (512,1024)]
    for i,j in centers:
        if min(i,j,511-i,511-j)<12:continue
        box=np.s_[i-12:i+13,j-12:j+13]
        patch=rgb[0][box]
        coarse=contour(patch,1)
        if coarse is None:continue
        mask=coarse
        if (forbidden[box]&mask).any():continue
        fine=contour(rgb[1][2*i-24:2*i+26,2*j-24:2*j+26],2)
        if fine is None:continue
        hires=fine.reshape(25,2,25,2).mean((1,3))
        stability=hires[mask].sum()/(mask.sum()+hires[~mask].sum())
        y,x=np.nonzero(mask)
        f=mask.sum()/((np.ptp(y)+1)*(np.ptp(x)+1))
        r,g,b=patch.transpose(2,0,1)
        rg=r-g
        ring=REGIONS[1][1]
        shade=np.median(g[ring])-g[mask].mean()
        color=rg[mask].mean()-np.median(rg[ring])
        avg=a[box][mask].mean()
        confidence=a[box][mask].max()
        concentration=avg-a[box][ring].mean()
        context=c[(y+i-12)//2,(x+j-12)//2].max()
        # A localized model peak must be corroborated by broad context
        # or a vivid chromatic boundary. Limit claims to compact islands.
        if not (.50<=confidence and concentration>=.25 and 0<=shade<=45 and color>=25 and f>=.5):
            continue
        if context<.25 and color<50:continue
        # Coarse-pixel rounding is larger relative to the perimeter for small masks.
        if stability < (.85 if mask.sum()>=32 else .75):continue
        yield stability * (confidence+concentration+min(.5,context)),box,mask

def active(p):
    ids,_=ndi.label(p,N)
    return bool(np.bincount(ids.ravel())[1:].max(initial=0)>=8)

def refine(im,a,c,b,m,base128,base512):
    """On existing alerts only. A and C drive confirmation. B and M are upstream."""
    p=base128.copy()
    q=base512.copy()
    valid=active(p)
    if a.shape!=(512,512) or c.shape!=(256,256) or q.shape!=(512,512) or p.shape!=(128,128):
        raise ValueError("Unexpected grid")
    if not (np.isfinite(a).all() and np.isfinite(c).all()):
        raise ValueError("Invalid probability")
    prior=np.bincount(ndi.label(q,N)[0].ravel())[1:]
    eligible=bool(valid and np.count_nonzero((prior>=8)&(prior<=128))>=3)
    added=projected=0
    if eligible:
        for _,box,mask in sorted(proposals(im,a,c,base512),key=lambda r:-r[0]):
            if (ndi.maximum_filter(q,3)[box]&mask).any():continue
            q[box]|=mask
            added+=1
            fresh=np.zeros_like(q)
            fresh[box]=mask
            # Nearest projection of the 512 pixel centers, checked separately.
            low=fresh[2::4,2::4]
            if 1<=low.sum()<=4 and ndi.label(low,N)[1]==1 and not (ndi.maximum_filter(p,3)&low).any():
                p|=low
                projected+=1
            if added>=3:break
    return dict(mask128=p,mask512=q,eligible=eligible,reason='added' if added else 'no_confirmation' if eligible else 'insufficient_prior',
                added512=added,added128=projected)

