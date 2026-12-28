"""Frozen SegFormer B0 features, local and global pooling, linear ridge head."""
from pathlib import Path
import json,hashlib,csv,sys,threading
import numpy as np
import torch
from scipy import ndimage as ndi
from safetensors.torch import load_file
from PIL import Image,ImageOps
from prepare import HERE,OUT,read,positives,STUDY

ROOT=HERE.parent
ENC=OUT/'12_Augmentation/Training/A/model.safetensors'
CACHE=OUT/'13_Hard_Negatives/Training/cache'
CONN=np.ones((3,3),bool)
LOCK=threading.Lock()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,rows,cols=None):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols or list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def proposals(mask):
    lab,n=ndi.label(mask,CONN)
    sizes=np.bincount(lab.ravel())
    items=[(-int(sizes[k]),y.start,x.start,k) for k,(y,x) in enumerate(ndi.find_objects(lab),1) if sizes[k]>=8]
    return [lab==k for _,_,_,k in sorted(items)]
def encoder():
    from eval_fixed import readmodel
    assert sha(ENC)==json.loads((CACHE/'train_ready.json').read_text())['encoder_sha']
    return readmodel(ENC)
@torch.inference_mode()
def encode(net,im):
    from eval_fixed import inp
    x=inp(im,512)[None]
    x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    stages=net[0](pixel_values=x,output_hidden_states=True).hidden_states
    return x,stages
def pool(stages,region):
    features=[]
    for v in stages:
        channels,h,w=v.shape
        k=128//h
        local=region.reshape(h,k,w,k).mean((1,3),dtype=np.float32)
        features.extend([np.average(v[:,local>0],1,weights=local[local>0]),v.mean((1,2))])
    return np.concatenate(features)
def guard(a,c):
    if not np.isfinite(a).all() or not np.isfinite(c).all():return 'invalid'
    if (a>=.90).sum()>1024:return 'large_support'
    if c.max()>=.90:return 'strong_context'
    return ''
def score(w,x):
    z=((torch.as_tensor(x,dtype=torch.double)-w['mu'])/w['sd']).clamp(-4,4)
    return (z@w['w']+w['bias']).tolist()
def load():
    meta=json.loads((HERE/'locked.json').read_text())
    for p in ['head.safetensors','verifier.py','prepare.py','../../12_Augmentation/Training/A/model.safetensors']:
        assert sha(HERE/p)==meta['sha256'][p]
    return (load_file(str(HERE/'head.safetensors')),encoder()),meta['threshold']
@torch.inference_mode()
def assess(im,a,c,mask128,params):
    (w,net),t=params
    regs=proposals(mask128)
    assert regs
    reason=guard(a,c)
    if reason:return reason,['']*len(regs)
    with LOCK:
        stages=[u[0].numpy() for u in encode(net,im)[1]]
        vals=score(w,np.stack([pool(stages,m) for m in regs]))
    if not np.isfinite(vals).all():return 'invalid',vals
    return ('veto' if max(vals)<t else 'retained'),vals

