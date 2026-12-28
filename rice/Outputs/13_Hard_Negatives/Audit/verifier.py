"""Fixed candidate. Only the supplied pixels and component geometry enter inference."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.ndimage import label,find_objects,binary_dilation,maximum_filter
from PIL import Image
from json import loads
BASE=Path(__file__).resolve().parent
NEIGH=np.ones((3,3),bool)
def features(im,pred128,prob128):
 ids,n=label(pred128,NEIGH)
 area=np.bincount(ids.ravel(),minlength=n+1)
 eligible=np.flatnonzero(area[1:]>=8)+1
 if not len(eligible):return ids,eligible,np.empty((0,0))
 boxes=find_objects(ids)
 x=np.asarray(im.convert('RGB').resize((128,128),Image.Resampling.BICUBIC),np.float32)/255
 r,g,b=x.transpose(2,0,1);light=x.mean(2);chroma=x.max(2)-x.min(2)
 green=g-(b+r)/2;red=r-g
 neutral=(chroma<.11)&(light>.55)
 blade=(green>.035)&(g>b)&(g>r-.03)
 gy,gx=np.gradient(light);grad=np.hypot(gy,gx)
 bright_edge=maximum_filter(neutral,5)
 data=[]
 for i in eligible:
  by,bx=boxes[i-1]
  sl=tuple(slice(max(0,b.start-5),min(b.stop+5,128))for b in (by,bx))
  y=ids[sl]==i
  y1=binary_dilation(y,NEIGH)
  band=binary_dilation(y1,NEIGH,iterations=3)&~pred128[sl]
  surrounding=band&blade[sl]
  if surrounding.sum()<3:surrounding=band
  if not surrounding.any():surrounding=~y
  if not surrounding.any():surrounding=y
  ring=y1&~y
  if not ring.any():ring=surrounding
  coords=np.stack(y.nonzero());c=coords-coords.mean(1,keepdims=True)
  lo,hi=np.linalg.eigvalsh(c@c.T/y.sum()+np.eye(2)*.2)
  f=[np.log1p(y.sum()),np.sqrt(lo/hi),y.sum()/((by.stop-by.start)*(bx.stop-bx.start)),ring.sum()/np.sqrt(y.sum())]
  for field in (green,red,light,chroma,grad):
   cut=field[sl];a=cut[y];bg=cut[surrounding]
   f.extend([a.mean(),a.std(),a.mean()-bg.mean(),a.min()-bg.mean(),a.max()-bg.mean()])
  for field in (neutral,blade,bright_edge):
   f.extend([field[sl][y].mean(),field[sl][ring].mean(),field[sl][band].mean() if band.any() else 0])
  data.append(f)
 return ids,eligible,np.asarray(data,np.float32)
@lru_cache(maxsize=1)
def rules():
 d=loads((BASE/'frozen.json').read_text())
 return d['threshold'],d['trees']
def score(x,trees):
 def s(t):
  k=0
  while t[k][0]>=0:
   j,cut,l,r=t[k];k=l if x[j]<=cut else r
  return t[k][1]
 return sum(map(s,trees))/len(trees)
def filter_mask(im,pred128,prob128,pred512=None):
 m=np.asarray(pred128,bool);result=(m if pred512 is None else np.asarray(pred512,bool)).copy()
 if m.sum()<8:return result
 ids,eligible,A=features(im,m,prob128)
 if not len(eligible):return result
 t,trees=rules();drop=[k for k,x in zip(eligible,A) if score(x,trees)<t]
 if not drop:return result
 reject=np.isin(ids,drop)
 if pred512 is None:return m&~reject
 return at_native(result,m,reject)
def at_native(result,m,reject):
 big,n=label(result,NEIGH)
 if n==0:return result
 grid=big.reshape(128,4,128,4).transpose(0,2,1,3)
 total=np.bincount(big.ravel(),minlength=n+1)
 bad=np.bincount(grid[reject].ravel(),minlength=n+1)
 keep=np.bincount(grid[m&~reject].ravel(),minlength=n+1)
 cut=(bad*2>total)&(keep==0);cut[0]=False
 return result&~cut[big]
