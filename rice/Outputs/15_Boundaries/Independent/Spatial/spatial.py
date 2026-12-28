"""Local two-class color contrast with topology-limited mask correction."""
import numpy as np
from PIL import Image
from scipy.ndimage import (binary_erosion, binary_dilation, binary_fill_holes, find_objects,
                           distance_transform_cdt, label, uniform_filter)
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'11_Suppression/Engine'))
from infer import policy, filtered

N = np.ones((3, 3), bool)


def _pad(box, r, side):
    return tuple(slice(max(0, x.start-r), min(side, x.stop+r)) for x in box)


def _flag(mask):
    return policy.regions(mask)[1][1:].max(initial=0) >= 8


def _contrast(rgb, prob, seed, unit):
    # Compare RGB and red-green opponency to nearby foreground and background prototypes.
    x = np.concatenate([rgb, (rgb[:, :, :1] - rgb[:, :, 1:2])*1.5], axis=2)
    def box(z):
        return uniform_filter(z, size=(6*unit+1, 6*unit+1, 1), mode='constant')
    def prototype(w):
        w = w[:, :, None].astype(np.float32)
        mass = box(w)
        return box(w*x)/np.maximum(1e-6, mass), mass[:, :, 0]
    fg, nf = prototype(seed)
    bg, nb = prototype(prob < .25)
    delta = fg-bg
    signed = ((2*x-fg-bg)*delta).sum(axis=2)
    affinity = np.clip(signed/((delta*delta).sum(axis=2)+30**2), -1, 1)
    return affinity*np.minimum(1, np.minimum(nf, nb)*20)


def _prepare(im, a, c, new, base):
    side = len(base)
    u = side//128
    p = policy.project(a, side)
    raw = p >= .90
    q = policy.project(new, side) if new is not None else p
    prob = .5*(p+q)
    context = policy.project(c, 128)
    if u != 1:
        context = context.repeat(u, axis=0).repeat(u, axis=1)
    rgb = np.asarray(im.resize((side, side), Image.Resampling.BILINEAR), np.float32)
    contrast = np.zeros_like(prob)
    ids, areas = policy.regions(base)
    peaks = policy.max_per(ids, prob, len(areas))
    # Local color guidance only near predictions.
    if len(areas) > 1:
        for k, box in enumerate(find_objects(ids), 1):
            sl = _pad(box, 6*u + 2, side)
            use = _pad(box, 3*u, side)
            rel = tuple(slice(a.start-b.start, a.stop-b.start) for a,b in zip(use,sl))
            contrast[use] = _contrast(rgb[sl], prob[sl], base[sl], u)[rel]
    return base, prob, context, contrast, ids, areas, peaks, rgb, raw


def _adjust(data):
    base, p, c, contrast, ids, areas, peaks, rgb, raw = data
    result = base.copy()
    side = len(base)
    u = side//128
    unit = u*u
    threshold, weight, grow, bridge = (.95, 1.6, .60, .70) if side==128 else (.985, 3., .80, .50)
    recover = .55
    confident = ((peaks >= .995) & (areas >= 32*unit))[1:].any()
    logits = np.log((p+1e-6)/(1-p+1e-6)) + weight*contrast
    def logit(x):
        return np.log(x/(1-x))
    for k, box in enumerate(find_objects(ids), 1):
        sl = _pad(box, 2*u+3, side)
        original = ids[sl] == k
        # Adjust high confidence, thick regions with local evidence. Keep the core connected.
        strong = (p[sl][original] >= .99).mean()
        if areas[k] >= 32*unit and strong >= .50:
            interior = binary_erosion(original,N,iterations=u,border_value=1)
            keep = interior | (original & (logits[sl] >= logit(threshold)))
            keep |= original & binary_fill_holes(keep)
            if keep.sum() >= .72*areas[k] and label(keep, N)[1] == 1:
                result[sl][original & ~keep] = False
        elif confident and areas[k] <= 16*unit and peaks[k] < .993:
            proposed = (logits[sl] >= logit(grow)) & (p[sl] >= .30)
            proposed = proposed & binary_dilation(original,N,iterations=2*u+2)
            regions, _ = label(proposed | original, N)
            add = binary_fill_holes(regions == regions[original][0])
            if add.sum() <= max(6*unit, 6*areas[k]) and add.sum() < 32*unit:
                if not np.any(binary_dilation(add, N) & result[sl] & ~original):
                    result[sl] |= add
    # Join only short supported paths leading from a weak fragment to a single neighbor.
    if confident:
        parts, sizes = policy.regions(result)
        for k, box in enumerate(find_objects(parts), 1):
            sl = _pad(box, 4*u+2, side)
            seed = parts[sl] == k
            if sizes[k] > 32*unit or p[sl][seed].max() > .995:
                continue
            distance = distance_transform_cdt(~seed)
            hood = distance <= 3*u+1
            targets = np.unique(parts[sl][hood & (parts[sl]>0) & ~seed])
            if len(targets) != 1 or sizes[targets[0]] < sizes[k]:
                continue
            other = parts[sl] == targets[0]
            overlap = distance + distance_transform_cdt(~other) <= distance[other].min() + u
            gap = hood & overlap & (p[sl] >= bridge) & ~result[sl]
            gap &= ~binary_dilation(result[sl] & ~seed & ~other, N)
            zones, count = label(gap,N)
            for j in range(1,count+1):
                path = zones == j
                if path.sum() > max(12*unit, sizes[k]):
                    continue
                touch = binary_dilation(path, N)
                if (touch & seed).any() and (touch & other).any():
                    # Avoid introducing large voids or touching a third fragment.
                    enclosed = binary_fill_holes(seed|path|other) & ~(seed|path|other)
                    if enclosed.sum() > 8*unit or np.any(binary_dilation(enclosed,N) & result[sl] & ~seed & ~other):
                        continue
                    result[sl] |= path | enclosed
                    break
    # Require separated, compact, cross-scale peaks for a new component.
    if confident:
        zones, sizes = policy.regions(p>=recover)
        for j, box in enumerate(find_objects(zones), 1):
            if sizes[j] < max(2, 2*unit) or sizes[j] >= 32*unit:
                continue
            sl = _pad(box, 4*u, side)
            island = zones[sl] == j
            if (binary_dilation(island, N, iterations=u) & (result[sl]|base[sl])).any():
                continue
            if (raw[sl] & island).any():
                continue
            if p[sl][island].max() < .75 or c[sl][island].max() < .70:
                continue
            local = _contrast(rgb[sl], p[sl], island, u)
            if local[island].mean() >= .18:
                result[sl] |= island
    # Remove enclosed pinholes inside a single component.
    holes, counts = policy.regions(binary_fill_holes(result) & ~result)
    if len(counts) > 1:
        comp = label(result,N)[0]
        for j, box in enumerate(find_objects(holes), 1):
            if counts[j] <= 4*unit:
                sl = _pad(box, 1, side)
                hole = holes[sl] == j
                if np.unique(comp[sl][binary_dilation(hole,N) & ~hole]).size == 1:
                    result[sl] |= hole
    if side == 128 and _flag(result) != _flag(base):
        return base.copy()
    return result


def refine(im, a, c, new=None, side=512, base=None):
    if side not in (128,512):
        raise ValueError('Expected a 128 or 512 square mask')
    if base is None:
        base = filtered(a,c,im,side)[0]
    if base.shape != (side,side):
        raise ValueError('Invalid base shape')
    if not base.any():
        return base.copy()
    return _adjust(_prepare(im, a, c, new, base))
