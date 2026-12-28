"""Component form of Diagnosis/detached.py, thresholds unchanged."""
from candidates import np,policy,binary_dilation
from scipy.ndimage import binary_closing,label
from PIL import Image
def reject(im,guard):
 if not guard.any():return np.zeros_like(guard)
 rgb=np.asarray(im.convert('RGB').resize((128,128),Image.Resampling.BICUBIC),dtype=np.int16)
 r,g,b=rgb.transpose(2,0,1)
 paper=(rgb.min(2)>=220)&(np.ptp(rgb,axis=2)<=24)
 if paper.mean()<.35:return np.zeros_like(guard)
 obj=binary_closing(np.pad(~paper,1),np.ones((3,3)))[1:-1,1:-1]
 comp,n=label(obj,np.ones((3,3)))
 green=(g-b>=12)&(g>=r-10)&(g>25)&obj
 counts=np.bincount(comp[green],minlength=n+1)
 if counts.max(initial=0)<256:return np.zeros_like(guard)
 blade=binary_dilation((counts>=16)[comp],np.ones((3,3)),iterations=2)
 def project(x):
  if x.shape==guard.shape:return x
  return np.asarray(Image.fromarray(x).resize(guard.shape[::-1],Image.Resampling.NEAREST))
 support,matter=project(blade),project(obj)
 ids,area=policy.regions(guard)
 overlaps=np.bincount(ids[support],minlength=len(area))
 visible=np.bincount(ids[matter],minlength=len(area))
 veto=(overlaps==0)&(visible>=area*.5)
 veto[0]=False
 return veto[ids]
if __name__=='__main__':
 from generate import get,here,photos
 for group in ['dev','benchmark','screen']:
  ids,a,b=get(group)
  sides=[128] if group=='screen' else [128,512]
  parts={side:[] for side in sides}
  for j,(uid,im) in enumerate(photos(group)):
   assert ids[j]==uid
   for side in sides:
    before=policy.masks(a[j],a[j],b[j],side,['guard'])['guard']
    parts[side].append(reject(im,before))
  for side in sides:
   x=np.stack(parts[side]);print(group,side,x.sum(),np.any(x,axis=(1,2)).sum(),flush=True)
   np.save(here/f'debris_{group}_{side}.npy',x)
