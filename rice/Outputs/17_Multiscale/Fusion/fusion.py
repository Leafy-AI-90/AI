"""Inference-only public API. No sample IDs, labels or paths as features."""
import numpy as np
from instances import separate
from proposals import additions,attach
from margin import decision
from tiles import candidate,high_detail,tiled

MODES=("separate","detail","learned","fusion","margin","joint")


def screen_flags(im,a,c,b=None,new=None):
    """Spatial edits preserve the baseline flag, so B, M and tiling are unnecessary here."""
    base=candidate.filtered(a,c,im,128)[0]
    active=bool(candidate.alert(base))
    keep=active and not decision(im,a,c,base)
    return {mode:keep if mode in ("margin","joint") else active for mode in MODES}


def variants(im,a,c,b,new,side=512,zoom=None):
    if side not in (128,512):
        raise ValueError("Grid must be 128 or 512")
    base128=candidate.filtered(a,c,im,128)[0]
    base=base128 if side==128 else candidate.filtered(a,c,im,side)[0]
    active=bool(candidate.alert(base128))
    suppress=active and decision(im,a,c,base128)
    _,adjust=candidate.modules()
    spatial=adjust(im,a,c,b,side,base.copy())
    separated=separate(base,spatial)

    def protect(mask):
        if side==128 and bool(candidate.alert(mask))!=active:
            return base.copy()
        return mask

    separated=protect(separated)
    if active:
        if not high_detail(im):
            zoom=None
        elif zoom is None:
            zoom=tiled(im)
        exclude=base|separated
        details=additions(im,a,c,new,zoom,exclude,"detail")
        learned=additions(im,a,c,new,zoom,exclude,"learned")
    else:
        details,learned=[],[]
    # A small fixed budget limits new disconnected components on each alert.
    limit=4 if side==128 else 3
    detail=protect(attach(separated,details,limit))
    learned_only=protect(attach(separated,learned,1))
    fused=protect(attach(separated,sorted(details+learned[:1],key=lambda x:-x[0]),limit))
    return dict(separate=separated,detail=detail,learned=learned_only,
                fusion=fused,margin=np.zeros_like(base) if suppress else base,
                joint=np.zeros_like(base) if suppress else fused)
