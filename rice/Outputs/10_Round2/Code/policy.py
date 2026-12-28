"""Fixed candidate definitions for round 2. No labels, filenames, or source metadata at inference."""
import numpy as np
from scipy.ndimage import label,binary_closing,maximum_filter
# Each variant has an explicit role including an ablation of postprocessing alone.
variants=['update','clean','context','average','verified','guard','old_filter']
def project(p,side):
 if p.shape==(side,side):return p
 stride=len(p)//side
 assert stride in (2,4)
 a=stride//2-1
 return (p[a::stride,a::stride]+p[a::stride,a+1::stride]+p[a+1::stride,a::stride]+p[a+1::stride,a+1::stride])*.25
def regions(p):
 ids,n=label(p,np.ones((3,3)))
 return ids,np.bincount(ids.ravel(),minlength=n+1)
def max_per(ids,scores,n):
 z=np.zeros(n,dtype=np.float32)
 np.maximum.at(z,ids.ravel(),scores.ravel())
 return z
def masks(learned,teacher,context,side,choices=variants):
 # Full, single output at the requested grid. 128 downsampling matches historical bilinear sampling.
 u=project(learned,side);o=project(teacher,side);c=project(context,128)
 confident=c.max()>=.85
 out={}
 for tag in choices:
  if tag=='update':
   out[tag]=u>=.9;continue
  if tag=='clean' or tag=='context':p=u
  elif tag=='average':p=(u+o)*.5
  else:p=o
  if tag in ('context','average','verified','old_filter') and not confident:
   out[tag]=np.zeros((side,side),bool);continue
  if tag=='guard' and c.max()<.5 and u.max()<.99:
   out[tag]=np.zeros((side,side),bool);continue
  a=p>=.9
  if side==512:
   # Fill narrow holes before rejecting isolated activation islands under half a legacy pixel.
   a=binary_closing(np.pad(a,1),structure=np.ones((3,3)))[1:-1,1:-1]
  ids,area=regions(a)
  keep=area>=(8 if side==512 else 1)
  if tag in ('verified','guard'):
   keep &= max_per(ids,u,len(area))>=(.80 if tag=='verified' else .70)
  if side==128:
   # A single weak pixel is not enough to define a region. Strong ones are retained.
   keep &= (area>1)|(max_per(ids,p,len(area))>=.95)
  keep[0]=False;out[tag]=keep[ids]
 return out

