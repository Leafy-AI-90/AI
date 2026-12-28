"""Inference-only two-grid local A consensus. Input images must be EXIF-corrected RGB."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent
MS = HERE.parents[1]/"17_Multiscale"
sys.path.insert(0,str(MS/"Fusion"))
from tiles import candidate, a_model, tiled

N = np.ones((3,3),bool)
MIN_SIDE = 896

@candidate.torch.inference_mode()
def local_field(im, extent=1152, quarter_turn=True):
    """Rotate input canvas, blend nine smooth overlapping windows, undo rotation, area resample."""
    torch = candidate.torch
    e,h = a_model()[:2]
    x = candidate.inp(im,extent)
    if quarter_turn:
        x = torch.rot90(x,1,(1,2))
    stride = (extent-512)//2
    overlap = 512-stride
    ramp = np.sin(np.pi*(np.arange(overlap)+.5)/(2*overlap))**2
    w = np.ones((3,512))
    w[1:,:overlap] = ramp
    w[:2,-overlap:] = 1-ramp
    canvas = np.zeros((extent,extent),np.float64)
    for i in range(3):
        y = slice(i*stride,i*stride+512)
        xs = [slice(j*stride,j*stride+512) for j in range(3)]
        predictions = candidate.forward(e,h,torch.stack([x[:,y,z] for z in xs]))[:,0].numpy()
        for j,z in enumerate(xs):
            canvas[y,z] += np.outer(w[i],w[j])*predictions[j]
    if quarter_turn:
        canvas = np.rot90(canvas,-1)
    if extent==1024:
        return canvas.reshape(512,2,512,2).mean((1,3)).astype('f')
    # Integrate exactly over each projected cell using the continuous summed-area table.
    return area_down(area_down(canvas,512).T,512).T.astype('f')

def area_down(data,n):
    step = data.shape[1]/n
    pos = np.arange(n+1)*step
    idx = np.minimum(pos.astype(int),data.shape[1]-1)
    integral = np.pad(np.cumsum(data,axis=1),((0,0),(1,0)))
    samples = integral[:,idx] + data[:,idx]*(pos-idx)
    return np.diff(samples,axis=1)/step

def grids(im,zoom=None):
    if zoom is None:
        zoom = tiled(im) if min(im.size)>=1024 else local_field(im,1024,False)
    return zoom,local_field(im)

def proposals(first,other,rgb):
    """Pair components at a support contour. Threshold the mean inside that footprint."""
    def blobs(field):
        labels,n=ndi.label(field>=.75,N)
        return labels,np.bincount(labels.ravel(),minlength=n+1),ndi.find_objects(labels)
    left,sa,ba=blobs(first)
    right,sb,bb=blobs(other)
    r,g,_=rgb.astype('f').transpose(2,0,1)
    rg=r-g
    stats=dict(left=len(ba),right=len(bb),overlapping=0,repeatable=0,quality=0)
    ranked=[]
    for i,box in enumerate(ba,1):
        if not 8<=sa[i]<=128: continue
        keys,counts=np.unique(right[box][left[box]==i],return_counts=True)
        for j,inter in zip(keys,counts):
            if not j or not 8<=sb[j]<=128: continue
            stats['overlapping']+=1
            agreement=float(inter/(sa[i]+sb[j]-inter))
            ratio=float(min(sa[i],sb[j])/max(sa[i],sb[j]))
            if agreement<.60 or ratio<.65: continue
            window=tuple(slice(max(0,min(x.start,y.start)-6),min(512,max(x.stop,y.stop)+6)) for x,y in zip(box,bb[j-1]))
            ia,ib=left[window]==i,right[window]==j
            shift=float(np.linalg.norm(np.subtract(ndi.center_of_mass(ia),ndi.center_of_mass(ib))))
            if shift>min(2.,.25*np.sqrt(min(sa[i],sb[j]))): continue
            stats['repeatable']+=1
            common=ia&ib
            union=ia|ib
            pa,pb=first[window],other[window]
            peak=float(np.minimum(pa,pb)[common].max())
            if peak<.99: continue
            # At .90 on the mean, each field is at least .80. No spill beyond either component.
            core=common&((pa+pb)>=1.8)
            if not 8<=core.sum()<=80 or ndi.label(core,N)[1]!=1: continue
            ring=ndi.binary_dilation(union,N,iterations=5)&~ndi.binary_dilation(union,N)
            if not ring.any(): continue
            contrast=float(rg[window][core].mean()-rg[window][ring].mean())
            shade=float(g[window][ring].mean()-g[window][core].mean())
            if contrast<15 or shade< -25: continue
            # Ring contrast is only a plausibility check. Rank by support across both views.
            score=peak+.06*agreement+.02*ratio+.02*min(contrast/45.,1.)
            mask=np.zeros_like(first,dtype=bool)
            mask[window]=core
            info=dict(iou=agreement,ratio=ratio,shift=shift,peak=peak,contrast=contrast,
                      area1=int(sa[i]),area2=int(sb[j]),pixels=int(core.sum()))
            ranked.append((score,mask,info))
    stats['quality']=len(ranked)
    return sorted(ranked,key=lambda row:-row[0]),stats

def attach(records,base):
    out=base.copy()
    side=len(base)
    added=[]
    forbidden=ndi.binary_dilation(out,N)
    for score,full,info in records:
        # Use the nearest-neighbor convention for a half-pixel tie on the 512 grid.
        mask=full if side==512 else full[2::4,2::4]
        if side==128 and (not 1<=mask.sum()<=5 or ndi.label(mask,N)[1]!=1): continue
        if np.any(mask&forbidden): continue
        out|=mask
        forbidden|=ndi.binary_dilation(mask,N)
        added.append(dict(**info,score=score,projected=int(mask.sum())))
        if len(added)>=3: break
    return out,added

def refine(im,a,c,b,m,base128,base512,zoom=None):
    """Use only native image, alert status, prior masks and optional cached tiles.tiled output."""
    if not candidate.alert(base128) or min(im.size)<MIN_SIDE:
        reason='inactive' if not candidate.alert(base128) else 'short_side_below_896'
        return dict(mask128=base128.copy(),mask512=base512.copy(),eligible=False,reason=reason,diagnostics={})
    fields=grids(im,zoom)
    rgb=np.asarray(im.resize((512,512),Image.Resampling.BICUBIC))
    records,stats=proposals(*fields,rgb)
    p,stats['added128']=attach(records,base128)
    q,stats['added512']=attach(records,base512)
    return dict(mask128=p,mask512=q,eligible=True,reason='two_grid',diagnostics=stats)

