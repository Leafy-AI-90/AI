"""Frozen second-stage tests. Look for actual local pigment change at source detail."""
from candidates import np,policy,binary_dilation
from chroma import vetoes as rgb_decisions
from PIL import Image
policies=['rim_pigment','rim_shadow','rim_discord','paper_shadow','guarded_union']
def vetoes(o,c,im):
    coarse=rgb_decisions(o,c,im)
    if not any(coarse.values()):return dict.fromkeys(policies,False)
    p=policy.project(o,128);q=policy.project(c,128)
    active=policy.masks(p,p,q,128,['guard'])['guard']
    window=binary_dilation(active,structure=np.ones((3,3)))
    local_support=float(q[window].max())
    roi=np.asarray(Image.fromarray(window).resize((512,512),Image.Resampling.NEAREST))
    vicinity=np.asarray(Image.fromarray(binary_dilation(window,structure=np.ones((3,3)),iterations=3)).resize((512,512),Image.Resampling.NEAREST))
    rgb=np.asarray(im.convert('RGB').resize((512,512),Image.Resampling.BICUBIC),dtype=np.int16)
    r,g,b=rgb.transpose(2,0,1)
    # Green, undamaged-looking reference near mark. If none, abstain.
    tissue=vicinity & ~roi & (g>r)&(g>b+12)
    if tissue.sum()<32:return dict.fromkeys(policies,False)
    # Presence of a compact warm streak at the sensor scale protects a marginal mark.
    def cluster(m):return policy.regions(m & roi)[1][1:].max(initial=0)>=5
    pigment=cluster((r>=g)&(g>=b+4)&(r>=b+8))
    mid_green=float(np.median(g[tissue]))
    # Alternative conservative protector for low-light brown or nearly black marks.
    shadow=cluster((g<.80*mid_green)&(r>=g*.85))
    keep=pigment or shadow
    return dict(rim_pigment=coarse['rim'] and not pigment,
                rim_shadow=coarse['rim'] and not keep,
                rim_discord=coarse['rim'] and local_support<.5 and not keep,
                paper_shadow=coarse['paper'] and not keep,
                guarded_union=coarse['rim_or_green'] and not keep)
def masks(o,c,im,side,names=None):
    original=policy.masks(o,o,c,side,['guard'])['guard']
    reject=vetoes(o,c,im)
    return {k:np.zeros_like(original) if reject[k] else original.copy() for k in (policies if names is None else names)}

