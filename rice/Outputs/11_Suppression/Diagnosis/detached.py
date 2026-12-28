"""Independent image-only inspection for spatially disconnected objects."""
import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing,binary_dilation,label
def detached(im,guard128):
 if not guard128.any():return False
 rgb=np.asarray(im.convert('RGB').resize((128,128),Image.Resampling.BICUBIC),dtype=np.int16)
 r,g,b=rgb.transpose(2,0,1)
 # Detect a clean neutral backdrop. Do not use in uncontrolled scenes.
 paper=(rgb.min(2)>=220)&(np.ptp(rgb,axis=2)<=24)
 if paper.mean()<.35:return False
 obj=binary_closing(np.pad(~paper,1),np.ones((3,3)))[1:-1,1:-1]
 comp,n=label(obj,np.ones((3,3)))
 # Deliberately broad evidence of green or yellow-green tissue.
 green=(g-b>=12)&(g>=r-10)&(g>25)&obj
 counts=np.bincount(comp[green],minlength=n+1)
 if counts.max(initial=0)<256:return False
 blade=(counts>=16)[comp]
 if np.any(binary_dilation(blade,np.ones((3,3)),iterations=2)&guard128):return False
 # Require the predicted object to be largely detached yet on visible matter.
 return bool((obj&guard128).sum()>=guard128.sum()*.5)

