"""Counterfactual for alerts beyond a traced backdrop boundary."""
import numpy as np
from scipy import ndimage as nd
from PIL import Image

N=np.ones((3,3),bool)


def trace_blade(green,paper):
    """Track both margins of an individual blade, allowing neighboring blades to touch."""
    if green.sum()<1600 or paper.sum()<1600:return False
    for hit,flat in ((green,paper),(green.T,paper.T)):
        # A narrow, uninterrupted run of green tissue flanked by neutral
        # pixels on both sides. Track both ends between nearby scan lines.
        run=nd.maximum_filter1d(hit[::4],5,axis=1)
        diff=np.diff(run.astype(np.int8),axis=1,prepend=0,append=0)
        row,L=np.nonzero(diff==1)
        R=np.nonzero(diff==-1)[1]-1
        ok=(L>=7)&(R<505)&(R-L>=12)&(R-L<=120)
        ok &= flat[4*row,np.maximum(0,L-7)]&flat[4*row,np.minimum(511,R+7)]
        row,L,R=row[ok],L[ok],R[ok]
        lasts=[]
        for i in range(128):
            current=[]
            for l,r in zip(L[row==i],R[row==i]):
                length=1
                for prev,pl,pr,n in lasts:
                    step=i-prev
                    if max(abs(l-pl),abs(r-pr))<=7*step and abs((r-l)-(pr-pl))<=4*step:
                        length=max(length,n+1)
                if length>=25:return True
                current.append((i,l,r,length))
            lasts=[q for q in lasts if q[0]>=i-1]+current
    return False


def boundary(paper):
    """Fit a common exterior-to-interior step by Hough voting, then least squares."""
    # A depth is a transition only when followed by a contiguous bright gap.
    gap=nd.minimum_filter1d(paper[:144],17,axis=0,origin=-8,mode='constant')
    depth=gap.argmax(0)
    x=np.flatnonzero((depth>=3)&(depth<=112))
    y=depth[x]
    if len(x)<64:return None
    best=0
    for slope in np.arange(-.8,.801,.01):
        offset=np.rint(y-slope*x).astype(int)+512
        votes=np.convolve(np.bincount(offset,minlength=1100),np.ones(7),'same')
        n=votes.max()
        if n>best:
            best=n
            agree=np.abs(offset-votes.argmax())<=3
    if best<64:return None
    slope,intercept=np.polyfit(x[agree],y[agree],1)
    inlier=x[np.abs(y-slope*x-intercept)<=4]
    if len(inlier)<64:return None
    # Even if the fitted line crosses a blade, never cut a column without its own gap.
    cut=np.zeros_like(paper)
    cut[:,inlier]=np.arange(512)[:,None]<depth[inlier]
    return cut


def geometry(rgb,a):
    r,g,b=rgb.astype(np.int16).transpose(2,0,1)
    paper=(rgb.min(2)>155)&(np.ptp(rgb,axis=2)<60)
    green=(g-r>=4)&(g-b>=18)&~paper
    if not trace_blade(green,paper):
        return None,'no paired blade margins'
    outside=np.zeros_like(paper)
    for k in range(4):
        cut=boundary(np.rot90(paper,k))
        if cut is not None:
            outside|=np.rot90(cut,-k)
    if not outside.any():return None,'no sustained backdrop edge'
    core=a>=.90
    # A's response includes a halo. Count it as exterior only on uninterrupted paper.
    halo=outside.copy()
    for _ in range(15):
        halo|=nd.maximum_filter(halo,3)&paper
    if (core&halo).sum()<.90*core.sum():return None,'mixed or interior evidence'
    if (core&outside).sum()<.40*core.sum():return None,'no direct support'
    if green[core&outside].mean()>.08:return None,'pigmented support'
    if (nd.uniform_filter(green.astype(np.float32),9)[core&outside]>.70).any():
        return None,'possible blade in support'
    # Preserve a separate 48-pixel interior core, including previously filtered ones.
    ids,_=nd.label(core&~halo,N)
    if np.bincount(ids.ravel())[1:].max(initial=0)>=48:
        return None,'independent interior component'
    if not trace_blade(green&~outside,paper):
        return None,'ambiguous blade after cut'
    # Extrapolate only from nearby paper; leave everything else unchanged.
    donor=nd.minimum_filter(paper&~outside,size=5)
    if not donor.any():return None,'no support for continuation'
    dist,ij=nd.distance_transform_edt(~donor,return_indices=True)
    if dist[outside].max()>135:return None,'unreliable continuation'
    alt=rgb.copy()
    alt[outside]=rgb[ij[0][outside],ij[1][outside]]
    return alt,'exterior'


def assess(im,a,c=None,b=None,m=None,base128=None):
    """Run only after a Joint_veto alert. True requests clearing both grids."""
    if a.shape!=(512,512) or not np.isfinite(a).all() or not (a>=.90).any():
        return dict(veto=False,eligible=False,reason='invalid or empty')
    rgb=np.asarray(im.convert('RGB').resize((512,512),Image.Resampling.BICUBIC))
    alt,reason=geometry(rgb,a)
    if alt is None:return dict(veto=False,eligible=False,reason=reason)
    from tiles import candidate,a_model
    with candidate.torch.inference_mode():
        e,h=a_model()[:2]
        p=candidate.forward(e,h,candidate.inp(Image.fromarray(alt),512)[None])[0,0].numpy()
    intervened=(a>=.90)&np.any(alt!=rgb,axis=2)
    if not intervened.any():return dict(veto=False,eligible=True,reason='empty intervention')
    score=float(p[intervened].max())
    persists=bool(candidate.alert(candidate.policy.project(p,128)>=.90))
    veto=bool(np.isfinite(p).all() and score<.5 and not persists)
    return dict(veto=veto,eligible=True,reason='exterior-dependent' if veto else 'counterfactual evidence',score=score)

