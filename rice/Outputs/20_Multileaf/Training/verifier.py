"""Patch evidence only. Input to veto must already be joint_veto positive."""
from pathlib import Path
import numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import label, uniform_filter
from PIL import Image
from safetensors.torch import load_file
import hashlib,json

here=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def frame(im):
 return np.array(im.resize((512,512),Image.Resampling.BICUBIC),dtype=np.uint8)
def patches(rgb,centers):
 # 104 px source includes rotational/translation context.
 t=np.pad(rgb,((52,52),(52,52),(0,0)),mode='reflect')
 return np.stack([t[y:y+104,x:x+104] for y,x in centers])
def peaks(a):
 labels,n=label(a>=.90,np.ones((3,3)))
 areas=np.bincount(labels.ravel())[1:]
 pts=[]
 for k in np.where(areas>=8)[0]+1:
  yy,xx=np.nonzero(labels==k);v=a[yy,xx]
  i=np.argmax(v)
  pts.append((int(yy[i]),int(xx[i])))
  if len(yy)>=64:
   j=np.argmin((yy-yy.mean())**2+(xx-xx.mean())**2)
   if abs(xx[j]-xx[i])+abs(yy[j]-yy[i])>6:pts.append((int(yy[j]),int(xx[j])))
 return pts
def prepare(x,mat):
 n=len(x)
 x=x.permute(0,3,1,2).float()/255
 views=[]
 for scale in (32/104,80/104):
  affine=mat.clone();affine[:,:,:2]*=scale
  grid=F.affine_grid(affine,(n,3,24,24),align_corners=False)
  views.append(F.grid_sample(x,grid,padding_mode='reflection',align_corners=False))
 return torch.stack(views,1)
class Net(nn.Module):
 def __init__(self):
  super().__init__()
  self.local=nn.Sequential(nn.Conv2d(10,16,3,2,1),nn.GroupNorm(4,16),nn.SiLU(),
   nn.Conv2d(16,24,3,2,1),nn.GroupNorm(4,24),nn.SiLU(),
   nn.Conv2d(24,24,3,2,1),nn.GroupNorm(4,24),nn.SiLU())
  self.out=nn.Sequential(nn.Linear(24*2,20),nn.SiLU(),nn.Linear(20,1))
 def forward(self,x):
  r,g,b=x.unbind(2);lum=.25*r+.5*g+.25*b
  v=torch.stack([(r-g)*6,(b-g)*5,(lum-.45)*3,(r-b)*4,(lum-lum.mean((2,3),keepdim=True))*6],2)
  f=self.local(v.flatten(1,2))
  return self.out(torch.cat([f.mean((2,3)),f[:,:,1,1]],1))[:,0]
def load(arm):
 if arm not in ('control','multi'):raise ValueError(arm)
 lock=json.loads((here/'locked.json').read_text())
 path=here/arm/'model.safetensors'
 if sha(path)!=lock[arm]['sha256'] or sha(here/'verifier.py')!=lock['code']:raise ValueError('file changed')
 m=Net();m.load_state_dict(load_file(str(path)));m.eval()
 m.limit=lock['limit']
 return m
@torch.inference_mode()
def scores(model,x):
 mat=torch.eye(2,3).unsqueeze(0).expand(len(x),2,3)
 v=prepare(x,mat)
 t=torch.cat([v,v.flip(-1),v.flip(-2),v.flip((-1,-2))])
 return model(t).sigmoid().reshape(4,len(x)).mean(0).numpy()
def guard(rgb,a,c):
 if not 0<int((a>=.90).sum())<=1024:return 'area'
 warm=uniform_filter(rgb[:,:,0].astype(np.float32)-rgb[:,:,1],3)
 core=a>=.90;wide=a>=.50
 if np.max(warm[wide])>=32 or np.median(warm[core])>6:return 'warm'
 y,x=np.nonzero(core);context=c[y//2,x//2]
 if np.median(context)>=.90:return 'agreement'
 return ''
def inspect(im,a,c,model):
 rgb=frame(im)
 shield=guard(rgb,a,c)
 if shield:return False,shield,None
 pts=peaks(a)
 if not pts or len(pts)>16:return False,'components',None
 p=float(scores(model,torch.from_numpy(patches(rgb,pts))).max())
 return p<model.limit,'local',p
def veto(im,a,c,b,m,mask128,model):
 return inspect(im,a,c,model)[0]

