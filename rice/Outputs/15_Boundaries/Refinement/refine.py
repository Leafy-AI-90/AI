"""Frozen spatial rules. Inputs are image pixels and probability maps only."""
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import (binary_closing, binary_dilation, binary_fill_holes,
                           binary_propagation, convolve, find_objects, label)
from pigment import pigment
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "11_Suppression/Engine"))
from infer import filtered, policy

N = np.ones((3,3),bool)
MODES = ("bridge","edges","recover","full","suppress","joint","free")


def clip_box(box, pad, side):
    return tuple(slice(max(0,s.start-pad), min(side,s.stop+pad)) for s in box)


def alert(m):
    return policy.regions(m)[1][1:].max(initial=0)>=8


def veto(im, raw):
    # Abstain if a surrounding green reference was unavailable for any candidate.
    evidence=pigment(im,raw>=.90)
    return bool(evidence) and all(r["area"]<=48 and r["pigment"]<=8 and r["dark"]<=8
        and r["shadow"]<=8 and r["shade"]>=.85 for r in evidence)


def bridge(mask, prob, floor=.65, radius=None):
    """Short gaps only. Link a lower-confidence fragment to a nearby region."""
    side=len(mask)
    u=side//128
    pad=(radius or (1 if u==1 else 2))*u
    ids,area=policy.regions(mask)
    top=policy.max_per(ids,prob,len(area))
    result=mask.copy()
    boxes=find_objects(ids)
    for k,b in enumerate(boxes,1):
        if area[k]>20*u*u or (top[k]>.997 and area[k]>4*u*u):
            continue
        sl=clip_box(b,2*pad+2,side)
        cur=ids[sl]
        region=cur==k
        # Require a path within a local band of the smaller region.
        nearby=binary_dilation(region,N,iterations=2*pad+1)
        others=np.unique(cur[nearby & (cur>0) & ~region])
        if len(others)!=1 or area[others[0]]<area[k]:
            continue
        other=cur==others[0]
        basin=region|other
        closed=binary_closing(np.pad(basin,pad),N,iterations=pad)[pad:-pad,pad:-pad]
        gap=nearby & closed & ~basin & (prob[sl]>=floor)
        if not gap.any():
            continue
        touch=binary_dilation(result[sl]&~basin,N)
        gap &= ~touch
        cc,count=label(gap,N)
        attached=np.zeros(count+1,bool)
        attached[cc[binary_dilation(region,N)]]=True
        joins=np.zeros(count+1,bool)
        joins[cc[binary_dilation(other,N)]]=True
        joined=attached&joins
        joined[0]=False
        result[sl] |= joined[cc]
    # Fill only small enclosed voids, avoiding disconnected islands in the hole.
    holes,n=label(binary_fill_holes(result)&~result)
    if n:
        sizes=np.bincount(holes.ravel())
        connected=label(result,N)[0]
        for h,b in enumerate(find_objects(holes),1):
            if sizes[h]>8*u*u:
                continue
            sl=clip_box(b,1,side)
            hole=holes[sl]==h
            rim=connected[sl][binary_dilation(hole,N)&~hole]
            if rim.size and rim.min()==rim.max() and (sizes[h]<=u*u or prob[sl][hole].mean()>=floor):
                result[sl]|=hole
    return result


def trim(mask,prob,limit=None,neighbors=None,core=.60):
    """Trim weakly supported outer edges without creating new fragments."""
    u=len(mask)//128
    limit=limit or (.95 if u==1 else .99)
    neighbors=neighbors or (5 if u==1 else 8)
    ids,area=policy.regions(mask)
    result=mask.copy()
    for k,box in enumerate(find_objects(ids),1):
        if area[k]<48*u*u:
            continue
        old=ids[box]==k
        if (prob[box][old]>=.99).mean()<core:
            continue
        support=convolve(old.astype(np.uint8),N.astype(np.uint8),mode="constant")
        cut=old & (support<=neighbors) & (prob[box]<limit)
        if cut.any() and cut.sum()<=.15*area[k] and label(old&~cut,N)[1]==1:
            result[box][cut]=False
    return result


def recover(mask,p,q,context,floor=.65,peak=.985):
    """Bounded hysteresis around low peak seeds and isolated cross-scale candidates."""
    side=len(mask)
    u=side//128
    ids,area=policy.regions(mask)
    top=policy.max_per(ids,p,len(area))
    result=mask.copy()
    for k,b in enumerate(find_objects(ids),1):
        if area[k]>8*u*u or top[k]>=peak:
            continue
        sl=clip_box(b,2*u,side)
        seed=ids[sl]==k
        support=(p[sl]+q[sl])*.5>=floor
        candidate=binary_propagation(seed,N,mask=support|seed)
        if candidate.sum()>max(4*u*u,3*area[k]) or candidate.sum()>=32*u*u:
            continue
        if (binary_dilation(candidate,N)&(result[sl]&~seed)).any():
            continue
        result[sl]|=candidate
    # Missing islands require spatial separation and independent support at 256.
    joint=(p+q)*.5
    low=joint>=floor
    cids,sizes=policy.regions(low)
    if len(sizes)>1:
        active=(sizes>=max(2,u*u)) & (sizes<24*u*u)
        active[0]=False
        active[np.unique(cids[binary_dilation(result,N,iterations=u)])]=False
        if active.any():
            coarse=policy.project(context,128)
            if side==512:
                coarse=coarse.repeat(4,0).repeat(4,1)
            corroborated=(coarse>=.90)&(joint>=.80)
            seed=np.bincount(cids[corroborated],minlength=len(sizes))>=max(1,u*u//4)
            result|=(active&seed)[cids]
    return result


def variants(im,a,c,new=None,side=512):
    if side not in (128,512):
        raise ValueError("Grid must be 128 or 512")
    base128=filtered(a,c,im,128)[0]
    active=alert(base128)
    base=base128 if side==128 else filtered(a,c,im,side)[0]
    if not base.any():
        return dict.fromkeys(MODES,base)
    raw=policy.project(a,128)
    reject=active and veto(im,raw)
    p=policy.project(a,side)
    q=policy.project(new,side) if new is not None else p
    confidence=.5*(p+q)
    edges=trim(base,confidence)
    joined=bridge(base,confidence)
    grown=recover(base,p,q,c) if active else base
    combo=bridge(edges,confidence) if not np.array_equal(edges,base) else joined
    free=(recover(combo,p,q,c) if active else combo) if not np.array_equal(combo,base) else grown

    def protect(candidate):
        return base if side==128 and alert(candidate)!=active else candidate

    full=protect(free)
    return dict(bridge=protect(joined),edges=protect(edges),recover=protect(grown),
                full=full,suppress=np.zeros_like(base) if reject else base,
                joint=np.zeros_like(base) if reject else full,free=free)


def refine(im,a,c,new=None,side=512,mode="full"):
    return variants(im,a,c,new,side)[mode]
