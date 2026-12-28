"""Frozen A prior plus a local, fully convolutional RGB decoder. No filenames or labels enter predictions."""
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file
import hashlib,json
here=Path(__file__).resolve().parent
def layer(cin,cout,k,stride=1,dilation=1):
 return nn.Sequential(nn.Conv2d(cin,cout,k,stride,dilation*(k//2),dilation=dilation,bias=False),nn.BatchNorm2d(cout),nn.SiLU())
class Multiscale(nn.Module):
 def __init__(self):
  super().__init__()
  self.fine=layer(12,12,1)
  self.context=nn.Sequential(layer(12,20,3,2),layer(20,20,3),layer(20,16,3,dilation=2),layer(16,12,1))
  self.decode=nn.Sequential(layer(24,12,1),nn.Conv2d(12,4,1))
  nn.init.zeros_(self.decode[-1].weight)
  nn.init.zeros_(self.decode[-1].bias)
 def forward(self,rgb):
  # Prior is added after the local convolutional path so the decoder cannot copy A.
  x=self.fine(F.pixel_unshuffle((rgb-.45)*4.,2))
  c=self.context(x)
  z=self.decode(torch.cat((x,F.interpolate(c,scale_factor=2,mode='bilinear',align_corners=False)),1))
  return F.pixel_shuffle(z,2)[:,0]
def prior(a):
 return torch.logit(a.clamp(.005,.998))
def load():
 path=here/'model.safetensors'
 meta=json.loads((here/'locked.json').read_text())
 if hashlib.sha256(path.read_bytes()).hexdigest()!=meta['hash'] or meta['threshold']!=.90:raise ValueError('Checkpoint verification failed')
 m=Multiscale();m.load_state_dict(load_file(str(path)))
 return m.eval().to(memory_format=torch.channels_last)
def resized(im,n):
 w,h=im.size
 return im.convert('RGB').resize((max(1,round(w*n/max(w,h))),max(1,round(h*n/max(w,h)))),Image.Resampling.BICUBIC)
def detail(rgb,model):
 h,w=rgb.shape[:2]
 x=torch.from_numpy(np.ascontiguousarray(rgb)).permute(2,0,1).float()[None]/255
 x=F.pad(x,(0,(-w)%4,0,(-h)%4),mode='replicate')
 y=model(x.contiguous(memory_format=torch.channels_last))[0,:h,:w]
 return F.interpolate(y[None,None],512,mode='bilinear',align_corners=False)[0,0]
def combine(a,l,h):
 p=prior(torch.tensor(a,dtype=torch.float32))
 return (p+l).sigmoid(),(p+h).sigmoid()
@torch.inference_mode()
def scales(im,a,c,model):
 if a.shape!=(512,512):raise ValueError('Expected a full 512-square map')
 lo,hi=[detail(np.array(resized(im,n)),model) for n in (512,1024)]
 left,right=combine(a,lo,hi)
 return left.numpy(),right.numpy()
@torch.inference_mode()
def predict(im,a,c,model):
 left,right=scales(im,a,c,model)
 return (left+right)*np.float32(.5)

