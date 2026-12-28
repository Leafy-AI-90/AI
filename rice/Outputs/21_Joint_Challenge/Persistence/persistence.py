"""Repeatability of every original A focus under two grid changes."""
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import maximum_filter
from PIL import Image
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"17_Multiscale/Fusion"))
from tiles import candidate,a_model
torch=candidate.torch

# Content size and top/left offsets. Both views retain the full photograph.
VIEWS=((494,5,13),(471,29,11))

def view(im,n,top,left):
    raw=np.asarray(im.convert("RGB").resize((n,n),Image.Resampling.BICUBIC))
    pad=((top,512-n-top),(left,512-n-left),(0,0))
    return torch.from_numpy(np.pad(raw,pad,mode="reflect")).permute(2,0,1).float()/255.

@torch.inference_mode()
def repeats(ims):
    e,h=a_model()[:2]
    for im in ims:
        x=torch.stack([view(im,*spec) for spec in VIEWS]).contiguous(memory_format=torch.channels_last)
        yield candidate.forward(e,h,x)[:,0].numpy()

def aligned(a,pair):
    y,x=np.nonzero(a>=.90)
    values=[]
    for p,(n,top,left) in zip(pair,VIEWS,strict=True):
        # Match class evidence within ±3 pixels of the mapped center.
        q=maximum_filter(p[top:top+n,left:left+n],7)
        iy=((y+.5)*(n/512)).astype(int)
        ix=((x+.5)*(n/512)).astype(int)
        values.append(q[iy,ix])
    return np.stack(values)

def decide(a,pair):
    """Clear only if every original core location fails in both repeats."""
    if (a.shape!=(512,512) or pair.shape!=(2,512,512)
            or not np.isfinite(a).all() or not np.isfinite(pair).all()
            or not (a>=.90).any()):
        return dict(veto=False,eligible=False,reason="invalid or empty evidence",score=1.,repeat_fraction=None,both_fraction=None)
    aligned_values=aligned(a,pair)
    matched=aligned_values>=.90
    best=aligned_values.max()
    veto=bool(best<np.float32(.90))
    return dict(veto=veto,eligible=True,reason="no local repeat" if veto else "local repeat",score=float(best),
                repeat_fraction=float(matched.any(0).mean()),both_fraction=float(matched.all(0).mean()))

def assess_batch(ims,aa,cc=None):
    """One two-view batch per image to keep the numerical path invariant."""
    return [decide(a,pair) for a,pair in zip(aa,repeats(ims),strict=True)]

def assess(im,a,c=None,b=None,m=None,base128=None):
    return assess_batch([im],[a])[0]
