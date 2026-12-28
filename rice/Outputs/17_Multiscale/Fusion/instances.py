"""Prevent growth from merging original A instances. No image IDs or labels."""
import numpy as np
from scipy.ndimage import binary_dilation, maximum_filter, minimum_filter, label, find_objects
N=np.ones((3,3),bool)


def boxes(box,pad,n):
    return tuple(slice(max(0,b.start-pad),min(n,b.stop+pad)) for b in box)


def separate(base, adjusted):
    """Regrow conflicting regions from prior seeds. Leave an 8-connected gap."""
    old,_=label(base,N)
    group,count=label(adjusted|base,N)
    pairs=np.unique(group[base].astype(np.int64)*(old.max()+1)+old[base])
    multiplicity=np.bincount(pairs//(old.max()+1),minlength=count+1)
    if not (multiplicity>1).any():
        return adjusted.copy()
    result=adjusted.copy()
    for j,box in enumerate(find_objects(group),1):
        if multiplicity[j]<2:
            continue
        active=group[box]==j
        seeds=active&base[box]
        owner=np.where(active,old[box],0)
        inf=owner.max()+1
        # Parallel one-pixel wavefronts. Disallow competing owners on the same
        # pixel and discard newly grown points that would touch another seed.
        for step in range(2*(len(base)//128)+1):
            low=minimum_filter(np.where(owner>0,owner,inf),size=3,mode="constant",cval=int(inf))
            high=maximum_filter(owner,size=3,mode="constant",cval=0)
            add=active & (owner==0) & (high>0) & (low==high)
            if not add.any():
                break
            trial=np.where(add,high,owner)
            low2=minimum_filter(np.where(trial>0,trial,inf),size=3,mode="constant",cval=int(inf))
            high2=maximum_filter(trial,size=3,mode="constant",cval=0)
            add&=low2==high2
            if not add.any():
                break
            owner[add]=high[add]
        # A former bridge should not inflate a weak seed by a large fraction.
        for k in np.unique(owner[seeds]):
            region=owner==k
            original=np.sum(region&seeds)
            if original<32*(len(base)//128)**2 or region.sum()>1.15*original:
                owner[region&~seeds]=0
        result[box][active]=owner[active]>0
    return result


def separated(base,mask):
    prior,n=label(base,N)
    out,count=label(mask,N)
    common=base&mask
    pairs=np.unique(out[common].astype(np.int64)*(n+1)+prior[common])
    return np.bincount(pairs//(n+1),minlength=count+1).max(initial=0)<=1
