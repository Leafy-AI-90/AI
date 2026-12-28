"""Independent RGB frame vetoes. The gate uses rendered pixels and predictions only."""
from candidates import np,policy,binary_dilation
from PIL import Image
policies=['paper','rim','rim_streak','green','rim_or_green']
def vetoes(o,c,im):
    p=policy.project(o,128);q=policy.project(c,128)
    active=policy.masks(p,p,q,128,['guard'])['guard']
    if not active.any():return dict.fromkeys(policies,False)
    rgb=np.asarray(im.convert('RGB').resize((128,128),Image.Resampling.BICUBIC),dtype=np.int16)
    r,g,b=rgb.transpose(2,0,1)
    # Neutral, light background or glare. Retain a local red/brown exception.
    white=(rgb.min(2)>=150)&(rgb.max(2)-rgb.min(2)<=30)
    rim=binary_dilation(white,structure=np.ones((3,3)),iterations=2)
    warm=(r-g>=15)&(r-b>=15)
    warm_core=warm&binary_dilation(active,structure=np.ones((3,3)))
    preserve=policy.regions(warm_core)[1][1:].max(initial=0)>=3
    bg_fraction=white[active].mean();edge_fraction=rim[active].mean()
    # Require spatially distributed evidence for a longitudinal glare streak.
    y,x=np.where(active);xy=np.stack([x,y],1)
    spread=np.linalg.svd(xy-xy.mean(0),compute_uv=False) if len(x)>1 else [0,0]
    streak=spread[0]>=8*max(1.,spread[1]) and np.ptp(xy,axis=0).max()>=16
    edges=edge_fraction>=.9 and not preserve
    paper=bg_fraction>=.5 and not preserve
    specular=edge_fraction>=.8 and streak and not preserve
    # Uniform green with no chromatic warm signal is a different failure mode.
    green=((g>=r)&(g>b))[active].mean()>=.95 and not preserve
    return dict(paper=paper,rim=edges,rim_streak=specular,green=green,rim_or_green=edges or green)
def masks(o,c,im,side,names=None):
    original=policy.masks(o,o,c,side,['guard'])['guard']
    reject=vetoes(o,c,im)
    return {k:np.zeros_like(original) if reject[k] else original.copy() for k in (policies if names is None else names)}

