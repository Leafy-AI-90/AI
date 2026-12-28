"""MobileNetV3 and Pyramid with a fourth input plane for a single tap."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from model import Pyramid,features,encoder,conv,turn
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from PIL import Image,ImageOps
from safetensors.torch import load_file
BASE=Path(__file__).resolve().parents[1]
N=256
def backbone():
    return encoder(BASE.parent/'weights/mobilenet_v3_large-5c1a4163.pth')
def letterbox(im):
    w,h=im.size
    s=N/max(w,h);a=max(1,round(w*s));b=max(1,round(h*s))
    x,y=(N-a)//2,(N-b)//2
    return (x,y,x+a,y+b)
def rgb(im):
    x,y,r,b=letterbox(im)
    frame=Image.new('RGB',(N,N),(124,116,104))
    frame.paste(im.convert('RGB').resize((r-x,b-y),Image.Resampling.BICUBIC),(x,y))
    return torch.from_numpy(np.array(frame)).permute(2,0,1).float()/255
def center(im,xy):
    x,y,r,b=letterbox(im)
    return [(x+(xy[0]+.5)*(r-x)/im.width)/N,(y+(xy[1]+.5)*(b-y)/im.height)/N]
def prompt(points):
    # Fourth plane, computed from user coordinates alone. A broad Gaussian
    # preserves distance information on reduced-resolution feature maps.
    axis=(torch.arange(N,dtype=torch.float32)+.5)/N
    dx=axis[None,None,:]-points[:,0,None,None]
    dy=axis[None,:,None]-points[:,1,None,None]
    return torch.exp(-(dx.square()+dy.square())/(2*.18**2))[:,None]
class TapPyramid(Pyramid):
    def __init__(self,transfer=False):
        super().__init__()
        if transfer:
            self.load_state_dict(load_file(str(BASE.parent/'runs/bok_v1/seed_0/decoder.safetensors')))
        # Additional path learns similarities to a feature vector sampled at the click.
        self.condition=nn.Sequential(conv(84,32,1),conv(32,40))
    def forward(self,feats,plane):
        maps=[F.pixel_unshuffle(feats[0],2),*feats[1:]]
        size=maps[0].shape[-2:]
        p=torch.cat([F.interpolate(layer(z),size=size,mode='bilinear',align_corners=False) for layer,z in zip(self.project,maps)],1)
        g=F.avg_pool2d(plane,4)
        w=g.pow(96)
        at=(p*w).sum((2,3),keepdim=True)/w.sum((2,3),keepdim=True).clamp_min(1e-6)
        c=self.condition(torch.cat([(p-at).abs(),g,g**4,g**16,g**64],1))
        return self.head[1:](self.head[0](p)+c)
def restore(prob,im):
    return np.asarray(Image.fromarray(prob.astype('float32')).crop(letterbox(im)).resize(im.size,Image.Resampling.BILINEAR))
def load_model(file):
    model=TapPyramid()
    model.load_state_dict(load_file(str(file)))
    return model.eval()
@torch.no_grad()
def infer(enc,model,im,xy):
    if not (0<=xy[0]<im.width and 0<=xy[1]<im.height):raise ValueError('Tap outside image')
    z=features(enc,rgb(im)[None])
    plane=prompt(torch.tensor([center(im,xy)]))
    return restore(model(z,plane).sigmoid()[0,0].numpy(),im)>=.5
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('image');ap.add_argument('x',type=int);ap.add_argument('y',type=int);ap.add_argument('output')
    ap.add_argument('--model',type=Path,default=BASE/'runs/full108/decoder.safetensors')
    args=ap.parse_args()
    torch.set_num_threads(4)
    im=ImageOps.exif_transpose(Image.open(args.image)).convert('RGB')
    mask=infer(backbone(),load_model(args.model),im,(args.x,args.y))
    out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    Image.fromarray(mask.astype('uint8')*255).save(out)
