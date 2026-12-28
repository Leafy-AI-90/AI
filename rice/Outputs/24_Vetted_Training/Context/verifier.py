"""Monotone photo verifier for the frozen joint_veto alert, using aligned A/C support."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch
from safetensors.torch import load_file
from prepare import HERE, OUT, read

ROOT=HERE.parent
CONN=np.ones((3,3),bool)
def save(p,rows,cols=None):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols or list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def proposals(mask):
    lab,n=ndi.label(mask,CONN)
    sizes=np.bincount(lab.ravel())
    items=[(-int(sizes[k]),y.start,x.start,k) for k,(y,x) in enumerate(ndi.find_objects(lab),1) if sizes[k]>=8]
    return [lab==k for _,_,_,k in sorted(items)]

def resize(im):
    return np.array(im.resize((512,512),Image.Resampling.BICUBIC))

def expand(m):
    return m.repeat(4,0).repeat(4,1)

FIELDS=('peak','mean','q25','coverage','overlap','collar','neighbour','warm90','warm50','local_warm','chroma')

def extract(rgb,a,c,regs):
    # Evaluate C on the actual high-confidence A pixels within each triggering region.
    cc=c.repeat(2,0).repeat(2,1)
    warmth=ndi.uniform_filter(rgb[:,:,0].astype(np.float32)-rgb[:,:,1],3)
    core=a>=.90
    total=int(core.sum())
    for region in regs:
        m=expand(region)&core
        yy,xx=np.nonzero(m)
        s=np.s_[max(0,yy.min()-12):yy.max()+13,max(0,xx.min()-12):xx.max()+13]
        loc=m[s]
        inner=ndi.maximum_filter(loc,9,mode='constant')
        outer=ndi.maximum_filter(loc,25,mode='constant')&~inner
        inside=cc[m]
        near=cc[s][inner&~loc]
        ring=warmth[s][outer]
        warm=warmth[m]
        median,q90=np.percentile(warm,[50,90])
        delta=median-np.median(ring) if ring.size else 255.
        chroma=np.median(np.ptp(rgb[m],axis=1))
        # A fraction of paired mass that is shared with C in a local 4-pixel neighbourhood.
        overlap=np.minimum(a[s][inner],cc[s][inner]).sum()/np.maximum(a[s][inner],cc[s][inner]).sum()
        feat=np.array([inside.max(),inside.mean(),np.percentile(inside,25),(inside>=.5).mean(),
                       overlap,near.mean() if near.size else 1.,cc[s][inner].max(),q90,median,delta,chroma],np.float32)
        yield feat,protect(feat,total,c.max())

def protect(x,count,global_c):
    peak,mean,_,coverage,_,_,neighbour,q90,med,delta,chroma=x
    if count>1536:return 'large_support'
    if global_c>=.95 or neighbour>=.90:return 'strong_context'
    # A weak peak or sparse agreement. Require more evidence if there is moderate support.
    weak=neighbour<.55 and mean<.40
    sparse=peak<.85 and mean<.55 and coverage<.60
    if not (weak or sparse):return 'local_agreement'
    pale=q90<15 and med<10 and delta<12
    neutral=weak and chroma<15 and med<3 and q90<20
    if not (pale or neutral):return 'pigment'
    return ''

def scores(weights,x):
    z=((x-weights['mu'])/weights['sd']).clamp(-3,3)
    return torch.sigmoid(z@weights['w']+weights['bias'])

def load():
    lock=json.loads((HERE/'locked.json').read_text())
    for name in ['model.safetensors','verifier.py','prepare.py']:
        if sha(HERE/name)!=lock['sha256'][name]:raise ValueError(name+' digest mismatch')
    return load_file(str(HERE/'model.safetensors')),lock['threshold']

def assess(im,a,c,mask128,params):
    w,t=params
    regs=proposals(mask128)
    if not regs:raise ValueError('Expected an active filtered 128 mask')
    if not np.isfinite(a).all() or not np.isfinite(c).all():return 'invalid',[1.]*len(regs)
    rows=list(extract(resize(im),a,c,regs))
    vals=scores(w,torch.from_numpy(np.stack([r[0] for r in rows]))).tolist()
    if not np.isfinite(vals).all():return 'invalid',vals
    for x,why in rows:
        if why:return why,vals
    return ('retained' if max(vals)>=t else 'veto'),vals
