"""Explicit distinction between neutral glare and local dark blemishes."""
from optical import np,policy,binary_dilation,rgb_decisions,Image,vetoes as conservative
from scipy.ndimage import median_filter
policies=['bright_rim','bright_streak','bright_union','light_only']
def vetoes(o,c,im,flip=None):
    base=rgb_decisions(o,c,im)
    if not any(base.values()):return dict.fromkeys(policies,False)
    p=policy.project(o,128);q=policy.project(c,128)
    active=policy.masks(p,p,q,128,['guard'])['guard']
    window=binary_dilation(active,structure=np.ones((3,3)))
    roi=np.asarray(Image.fromarray(window).resize((512,512),Image.Resampling.NEAREST))
    vicinity=np.asarray(Image.fromarray(binary_dilation(window,structure=np.ones((3,3)),iterations=3)).resize((512,512),Image.Resampling.NEAREST))
    rgb=np.asarray(im.convert('RGB').resize((512,512),Image.Resampling.BICUBIC),dtype=np.int16)
    r,g,b=rgb.transpose(2,0,1)
    tissue=vicinity & ~roi & (g>r)&(g>b+12)
    if tissue.sum()<32:return dict.fromkeys(policies,False)
    # Deep local contrast, or red hue combined with a green-channel decrement.
    mid=float(np.median(g[tissue]))
    colour=(r>=g)&(g>=b+4)&(r>=b+8)
    strong=((g<.8*mid)&colour)|(g<.5*mid)
    protect=policy.regions(strong&roi)[1][1:].max(initial=0)>=5
    # A pure highlight is brighter than the local blade even in its lower quartile.
    foreground=np.asarray(Image.fromarray(active).resize((512,512),Image.Resampling.NEAREST))
    raised=np.quantile(g[foreground],.25)>mid
    streak=base['rim_streak'] and not protect
    bright=base['rim'] and not protect
    pure=raised and base['rim'] and not protect
    independent=conservative(o,c,im)['guarded_union']
    return dict(bright_rim=bright,bright_streak=streak,bright_union=bright or independent,light_only=pure or independent)

