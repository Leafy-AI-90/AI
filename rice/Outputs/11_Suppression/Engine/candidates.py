"""Round 11 prespecified spatial and confidence tests. No access to labels or paths."""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'10_Round2'/'Code'))
import policy
policies=['guard','local_agreement','island','weak_peak','split_evidence','orphan']
def veto(o,c):
    # Same low-resolution scale for the veto, regardless of requested output grid.
    p=policy.project(o,128)
    q=policy.project(c,128)
    active=policy.masks(p,p,q,128,['guard'])['guard']
    if not active.any():return dict.fromkeys(policies,False)
    peak=float(p[active].max())
    hood=binary_dilation(active,structure=np.ones((3,3)),iterations=2)
    local=float(q[hood].max())
    strong_core=peak>=.99
    _,counts=policy.regions(active)
    singleton=len(counts)==2
    return dict(guard=False,
      local_agreement=not strong_core and local<.5,
      island=singleton and not strong_core and local<.1,
      weak_peak=singleton and peak<.95 and local<.85,
      split_evidence=local<.1 and float(q.max())>=.85 and not strong_core,
      orphan=singleton and float(q.max())<.05)
def masks(o,c,side,names=None):
    names=policies if names is None else names
    assert side in (128,512)
    if o.ndim==3:
        assert len(o)==len(c)
        parts=[masks(a,b,side,names) for a,b in zip(o,c)]
        return {k:np.stack([r[k] for r in parts]) for k in names}
    assert o.ndim==c.ndim==2 and len(o)>=side
    guard=policy.masks(o,o,c,side,['guard'])['guard']
    v=veto(o,c)
    return {k:np.zeros_like(guard) if v[k] else guard.copy() for k in names}
