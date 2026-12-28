"""A frozen 2x tiler, matching the previous 9-window reference implementation."""
from pathlib import Path
from functools import lru_cache
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]
sys.path.insert(0,str(OUT/"15_Boundaries/Independent"))
import candidate

@lru_cache(maxsize=1)
def a_model():
    return candidate.load_arm("A")


def high_detail(im):
    return min(im.size)>=1024


@candidate.torch.inference_mode()
def tiled(im, pair=None):
    if not high_detail(im):
        raise ValueError("Insufficient source resolution")
    e,h=(pair or a_model())[:2]
    x=candidate.inp(im,1024)
    ramp=np.sin(np.pi*(np.arange(256)+.5)/512)**2
    w=[np.r_[np.ones(256),1-ramp],np.r_[ramp,1-ramp],np.r_[ramp,np.ones(256)]]
    windows=[(slice(i*256,i*256+512),slice(j*256,j*256+512),np.outer(w[i],w[j])) for i in range(3) for j in range(3)]
    tiles=candidate.torch.stack([x[:,y,z] for y,z,_ in windows])
    predictions=candidate.torch.cat([candidate.forward(e,h,batch)[:,0] for batch in tiles.split(3)]).numpy()
    canvas=np.zeros((1024,1024),np.float64)
    for (y,z,wt),p in zip(windows,predictions):
        canvas[y,z]+=wt*p
    return canvas.reshape(512,2,512,2).mean((1,3)).astype(np.float32)

