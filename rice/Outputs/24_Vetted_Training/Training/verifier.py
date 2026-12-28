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
def features(rgb,mask):
    # RGB inside the supplied mask and a ring 2 to 8 cells away.
    # The ring supplies context only. It never receives a target.
    yy,xx=np.nonzero(mask)
    sl=np.s_[max(0,yy.min()-9):yy.max()+10,max(0,xx.min()-9):xx.max()+10]
    m=mask[sl]
    ring=ndi.maximum_filter(m,17,mode='constant') & ~ndi.maximum_filter(m,3,mode='constant')
    r,g,b=rgb[sl].transpose(2,0,1)
    channels=np.stack([r-g,g-b,(r+2*g+b)/4,np.maximum.reduce([r,g,b])-np.minimum.reduce([r,g,b])],axis=2)
    inside=channels[m]
    outside=channels[ring] if ring.any() else inside
    low,med,high=np.percentile(inside,[10,50,90],axis=0)
    lo,mid,hi=np.percentile(outside,[10,50,90],axis=0)
    # relative contrast, within-mask colour range, edge contrast,
    # warm patch strength, and chroma. No global scene or photo identifier.
    return np.r_[med[:2],med[3],high[0],low[0],med-mid,high-low,hi-lo,high[0]-mid[0],low[2]-mid[2]].astype('float32')
def expand(mask):
    return mask.repeat(2,0).repeat(2,1)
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
    x=torch.from_numpy(np.stack([features(rgb,expand(m)) for m in regs]))
    vals=scores(w,x).tolist()
    core=a>=.90
    if not np.isfinite(vals).all() or not np.isfinite(a).all() or not np.isfinite(c).all():
        return 'invalid',vals
    if core.sum()>1024: return 'large_support',vals
    if c.max()>=.97: return 'strong_context',vals
    if max(vals)>=t: return 'retained',vals
    return 'veto',vals
