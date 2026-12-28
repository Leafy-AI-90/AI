"""Colour and local feature algorithms used in both training and evaluation."""
import numpy as np
from scipy import ndimage as nd
from PIL import Image
def lab(rgb):
    # sRGB D65, standard CIE L*a*b*
    a=rgb.astype(np.float32)/255
    a=np.where(a>.04045,((a+.055)/1.055)**2.4,a/12.92)
    t=a@np.array([[.4124564,.3575761,.1804375],[.2126729,.7151522,.0721750],[.0193339,.119192,.9503041]],np.float32).T
    t/=np.array([.95047,1.,1.08883],np.float32)
    f=np.where(t>(6/29)**3,np.cbrt(t),t*(841/108)+4/29)
    x,y,z=f.transpose(2,0,1)
    return 116*y-16,500*(x-y),200*(y-z)
def clahe(g):
    # Eight-by-eight tiles, 256 bins, two times uniform clip, bilinear CDF interpolation.
    n=g.shape[0];b=n//8;assert g.shape==(n,n) and n%8==0
    u=np.rint(np.clip(g,0,1)*255).astype(np.uint8)
    tiles=u.reshape(8,b,8,b).transpose(0,2,1,3).reshape(64,-1)
    hist=np.array([np.bincount(t,minlength=256) for t in tiles],np.float32)
    np.minimum(hist,2*b*b/256,out=hist)
    hist+=(b*b-hist.sum(1,keepdims=True))/256
    lut=(np.cumsum(hist,axis=1)/(b*b)).reshape(8,8,256)
    coord=np.clip((np.arange(n,dtype=np.float32)+.5)/b-.5,0,7)
    lo=coord.astype(int);hi=np.minimum(lo+1,7);w=(coord-lo).astype(np.float32)
    def row(k):return (1-w)*lut[k[:,None],lo,u]+w*lut[k[:,None],hi,u]
    return (1-w[:,None])*row(lo)+w[:,None]*row(hi)
def derive(rgb):
    L,a,b=lab(rgb);g=np.clip(L/100,0,1).astype(np.float32)
    smooth=nd.gaussian_filter(g,.75)
    sx=nd.correlate1d(nd.correlate1d(smooth,[-1.,0.,1.],axis=1),[3.,10.,3.],axis=0)/32
    sy=nd.correlate1d(nd.correlate1d(smooth,[-1.,0.,1.],axis=0),[3.,10.,3.],axis=1)/32
    edge=np.hypot(sx,sy)
    bh=nd.grey_closing(g,size=(15,15))-g
    return np.stack([clahe(g),edge,a,b,bh]).astype(np.float32)
def scaled(m):
    return np.clip((m-np.array([.5,0,0,0,0],np.float32)[:,None,None])/np.array([.22,.07,24,35,.15],np.float32)[:,None,None],-4,4)
def resize(im,side):
    return np.array(im.convert('RGB').resize((side,side),Image.Resampling.BICUBIC))

