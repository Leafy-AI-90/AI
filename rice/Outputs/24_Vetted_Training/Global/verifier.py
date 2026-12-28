"""Whole-photo veto for the frozen joint_veto research detector."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.special import expit
from prepare import HERE, OUT, read

ROOT = HERE.parent
CONN = np.ones((3, 3), bool)

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def save(path, rows, cols=None):
    with path.open('w', encoding='utf8', newline='') as f:
        w=csv.DictWriter(f, fieldnames=cols or list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def proposals(mask):
    lab,_ = ndi.label(mask, CONN)
    sizes=np.bincount(lab.ravel())
    items=[(-int(sizes[k]),y.start,x.start,k) for k,(y,x) in enumerate(ndi.find_objects(lab),1) if sizes[k]>=8]
    return [lab==k for _,_,_,k in sorted(items)]

FIELDS=('warm_peak','warm_interior','warm_patch','warm_coverage','contrast','red_spread',
        'context_peak','peak_interior','context_mean','evidence_area','paired_mass',
        'peak_consensus','core_mass','interior_mass','outside_mass','islands')

def extract(rgb, a, c):
    """Compute a single feature vector across the frame, including weak, untriggered sites."""
    r,g,b=rgb.astype(np.float32).transpose(2,0,1)
    green=((g-b>10)&(g-r>=4)).astype(np.float32)
    box=ndi.uniform_filter
    envelope=np.maximum(box(green,41),box(green,81))
    inside=envelope>.61
    warm=box(r-g,3)
    diff=warm-box(warm,41)
    peak=warm.max()
    interior=warm[inside].max(initial=0)
    patch=box(warm,7)[inside].max(initial=0)
    coverage=np.log1p((inside&(warm>=7)).sum())
    contrast=diff[inside].max(initial=0)
    spread=np.std(warm[inside]) if inside.any() else 0.
    # Work on the coarser grid with the highest A probability in each cell.
    pooled=a.reshape(256,2,256,2).max((1,3))
    core=a>=.9
    count=core.sum()
    ac=c.repeat(2,0).repeat(2,1)
    mean_c=ac[core].mean() if count else 1.
    peak_inside=(ac*envelope).max()
    pair=pooled*c
    mass=np.maximum(pair-.25,0.)
    beyond=ndi.maximum_filter(pooled,13)<.9
    islands,n=ndi.label(pair>.40,CONN)
    island_count=np.sum(np.bincount(islands.ravel())[1:]>=3)
    x=np.array([peak,interior,patch,coverage,contrast,spread,c.max(),peak_inside,mean_c,
                np.log1p((c>.5).sum()),np.log1p(mass.sum()),pair.max(),np.log1p(count),
                np.log1p((inside&core).sum()),np.log1p(mass[beyond].sum()),np.log1p(island_count)])
    reason=''
    if green.mean()<.03 or not inside.any(): reason='uncertain_blade'
    elif count>1280: reason='extensive'
    elif c.max()>=.82 or mean_c>=.48: reason='context'
    elif peak>=36 or interior>=11: reason='warm_patch'
    elif peak_inside>=.47 and peak>=10: reason='interior_consensus'
    return x,reason

def probability(par, x):
    z=np.clip((x-par['mu'])/par['sd'],-3.,3.)
    return expit(z@par['w']+par['b'])

def load():
    lock=json.loads((HERE/'locked.json').read_text())
    for name in ('model.npz','verifier.py','prepare.py'):
        if sha(HERE/name)!=lock['sha256'][name]:
            raise ValueError('Digest mismatch for '+name)
    with np.load(HERE/'model.npz',allow_pickle=False) as f:
        return dict(f),lock['threshold']

def assess(im,a,c,mask128,params):
    if not (a.shape==(512,512) and c.shape==(256,256) and mask128.shape==(128,128)):
        raise ValueError('Expected native 512, 256, 128 maps')
    n=len(proposals(mask128))
    if not n: raise ValueError('Expected a triggered photo')
    if not (np.isfinite(a).all() and np.isfinite(c).all()):
        return 'invalid',[1.]*n
    par,threshold=params
    rgb=np.asarray(im.resize((512,512), Image.Resampling.BICUBIC))
    x,guard=extract(rgb,a,c)
    p=float(probability(par,x))
    if not np.isfinite(p): return 'invalid',[1.]*n
    # All regions are assigned the same photo score for the paired audit.
    return guard or ('veto' if p<threshold else 'retained'),[p]*n

