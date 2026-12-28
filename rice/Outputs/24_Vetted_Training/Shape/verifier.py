"""Photo veto on frozen joint_veto. Each trigger is a complete filtered 128-grid component."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch
from safetensors.torch import load_file
HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]
ROOT=HERE.parent
CONN=np.ones((3,3),bool)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def save(p,rows,cols=None):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols or list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for part in iter(lambda:f.read(2**20),b''): h.update(part)
    return h.hexdigest()
def rgb256(im):
    a=np.asarray(im.resize((512,512),Image.Resampling.BICUBIC),np.float32)
    return a.reshape(256,2,256,2,3).mean((1,3))
def proposals(mask):
    lab,n=ndi.label(mask,CONN)
    sizes=np.bincount(lab.ravel())
    items=[(-int(sizes[k]),y.start,x.start,k) for k,(y,x) in enumerate(ndi.find_objects(lab),1) if sizes[k]>=8]
    return [lab==k for _,_,_,k in sorted(items)]
def expand(mask):
    return mask.repeat(2,0).repeat(2,1)

def simulated(loc):
    # Map each original lesion to occupied cells on the actual 128 grid.
    # Mimic the minimum 8-cell proposal, without discarding tiny lesions.
    y,x=np.array(loc)/4
    m=np.zeros((128,128),bool)
    m[y.astype(int),x.astype(int)]=True
    if m.sum()<8:
        yy,xx=np.indices(m.shape)+.5
        d=(yy-y.mean()-.125)**2+(xx-x.mean()-.125)**2
        d[m]=-1
        m.flat[np.argpartition(d.ravel(),7)[:8]]=True
    return expand(m)

def features(rgb,mask):
    sites=np.transpose(np.nonzero(mask))
    # Sample transverse profiles at 2px intervals along the fitted major axis.
    org=sites.mean(0)
    vv,vec=np.linalg.eigh(np.cov(sites.T))
    width,length=np.sqrt(np.maximum(12*vv,1))
    along=(sites-org)@vec[:,1]
    t=np.linspace(along.min()+.5,along.max()-.5,max(4,round(np.ptp(along)/2)))
    mid=org+t[:,None]*vec[:,1]
    y,x=(mid[:,None]+np.arange(-6,7)[None,:,None]*vec[:,0]).round().astype(int).transpose(2,0,1)
    valid=(y>=0)&(y<256)&(x>=0)&(x<256)
    y,x=y.clip(0,255),x.clip(0,255)
    p=rgb[y,x]
    ch=np.ptp(p,axis=2)
    lum=p.mean(2)
    rg=p[:,:,0]-p[:,:,1]
    # A pale, low-chroma flank must track the response to within 3 pixels.
    # Require green tissue on the other side along the same axis.
    bg=valid&(ch<=20)&(lum>=95)
    leaf=valid&(ch>=28)&(rg<=0)
    def profile(sign):
        a=6+sign*np.arange(3,7)
        b=6-sign*np.arange(3,7)
        clear=bg[:,a].sum(1)>=3
        green=leaf[:,b].sum(1)>=2
        paired=clear&green
        delta=np.median(lum[:,a],1)-np.median(lum[:,b],1)
        return np.array([paired.mean(),clear.mean(),green.mean(),
            bg[:,a[0]].mean(),np.median(delta),np.median(ch[:,a]),
            np.median(ch[:,b]),np.std(np.median(lum[:,a],1)),
            np.median(rg[:,b])])
    flank=max([profile(1),profile(-1)],key=lambda q:tuple(q[:2]))
    r,g,b=rgb[mask].T
    warm=r-g
    value=(r+2*g+b)/4
    peak=rg[:,4:9].max(1)
    return np.r_[flank,width,np.log(length/width),mask.sum()/length,
        np.percentile(warm,[10,50,90,99]),np.percentile(value,[10,50,90]),
        np.median(g-b),np.std(peak),peak.max()-np.median(peak)].astype('float32')

def guard(row):
    paired,neutral,green,close,gap,ch,leaf,spread,rg,width,elong,thick=row[:12]
    if width>8 or elong<np.log(1.8) or thick>8: return 'broad'
    if paired<.70 or neutral<.8 or close<.65 or gap<45 or spread>27: return 'flanks'
    if row[-1]>16 or row[-2]>10: return 'focus'
    return ''
def protection(im,a,c):
    if not np.isfinite(a).all() or not np.isfinite(c).all():return 'invalid'
    if not 0<(a>=.90).sum()<=4096: return 'support'
    if c.max()>=.97: return 'context'
    # Protect any coherent warm focus in the entire proposal field, including
    # fragments discarded by earlier stages. Weaker warm areas more than
    # 3 pixels at 256 resolution from a neutral background are protected too.
    rgb=np.asarray(im.resize((512,512),Image.Resampling.BICUBIC),np.float32)
    rg=ndi.uniform_filter(rgb[:,:,0]-rgb[:,:,1],3)
    active=a>=.50
    if rg[active].max()>=35:return 'pigment'
    bg=(np.ptp(rgb,axis=2)<=20)&(rgb.mean(2)>=95)
    near=ndi.maximum_filter(bg,13)
    if np.any(active&~near&(rg>=15)):return 'interior'
    return ''

def scores(weights,x):
    z=((x-weights['mu'])/weights['sd']).clamp(-3,3)
    return torch.sigmoid(z@weights['w']+weights['bias'])
def load():
    lock=json.loads((HERE/'locked.json').read_text())
    for name in ['model.safetensors','verifier.py']:
        if sha(HERE/name)!=lock['sha256'][name]: raise ValueError(name+' digest mismatch')
    return load_file(str(HERE/'model.safetensors')),lock['threshold']
def assess(im,a,c,mask128,params):
    w,t=params
    regs=proposals(mask128)
    if not regs: raise ValueError('Expected an active filtered 128 mask')
    rgb=rgb256(im)
    x=np.stack([features(rgb,expand(m)) for m in regs])
    vals=scores(w,torch.from_numpy(x)).tolist()
    if not np.isfinite(vals).all():return 'invalid',vals
    reason=protection(im,a,c) or next((e for row in x if (e:=guard(row))),'')
    if reason:return reason,vals
    if max(vals)>=t: return 'retained',vals
    return 'veto',vals

