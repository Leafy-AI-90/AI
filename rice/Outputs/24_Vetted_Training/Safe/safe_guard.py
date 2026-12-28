"""Fit-only prototype guard. Only call assess() on active joint_veto photos."""
from pathlib import Path
import hashlib,csv,json,sys
import numpy as np
from scipy import ndimage as ndi
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=ROOT.parent
sys.path.insert(0,str(ROOT/'Training'))
from verifier import read,save,sha,proposals,CONN

def describe(im,a,c,base):
    """One row per photo, preserving evidence from even subthreshold fragments."""
    assert a.shape==(512,512) and c.shape==(256,256) and base.shape==(128,128)
    core=a>=.90
    broad=a>=.50
    rgb=np.asarray(im.resize((512,512),Image.Resampling.BICUBIC),np.float32)
    r,g,b=rgb.transpose(2,0,1)
    lum=(r+2*g+b)*.25
    warmth=ndi.uniform_filter(r-g,3)
    yellow=ndi.uniform_filter(g-b,3)
    # Bright low-chroma surround. Find distances to this region and the
    # proportion of each core that hugs the blade boundary.
    spread=np.maximum.reduce([r,g,b])-np.minimum.reduce([r,g,b])
    paper=((lum>165)&(spread<35))|((lum>200)&(spread<55))
    paper=ndi.uniform_filter(paper.astype(np.float32),7)>.85
    near=ndi.maximum_filter(paper,13)
    green=(g>r)&(g>b+12)&~paper
    ring=ndi.maximum_filter(core,29)&~ndi.maximum_filter(core,7)
    leaf=ring&green
    local=leaf if leaf.sum()>=24 else ring if ring.any() else core
    yy,xx=np.nonzero(core)
    align=c[yy//2,xx//2]
    # Detect strong interior warm or dark evidence anywhere in the photo.
    ref=np.median(lum[local])
    red=(warmth>=8)&(r>b+8)&(g>=b-4)
    gray=(lum>100)&(spread<25)&~near
    dark=(lum<.72*ref)&~near
    def cluster(m):
        labels,n=ndi.label(m,CONN)
        return np.bincount(labels.ravel())[1:].max(initial=0)
    regs=proposals(base)
    def shape(mask):
        y,x=np.nonzero(mask)
        minor,major=np.linalg.eigvalsh(np.cov([y,x],bias=True)+np.eye(2)/12)
        return np.sqrt(minor/major),mask.sum()/((1+np.ptp(y))*(1+np.ptp(x)))
    f=[]
    for m in regs:
        y,x=np.nonzero(m.repeat(4,0).repeat(4,1)&core)
        if not y.size:continue
        f.append([*shape(m),near[y,x].mean(),warmth[y,x].mean(),red[y,x].mean(),
                  c[y//2,x//2].mean(),(lum[y,x].mean()-ref)])
    f=np.asarray(f)
    lo,med,hi=np.percentile(warmth[core],[5,50,95])
    qlum=np.percentile(lum[core],[10,50,90])
    return dict(
        area=core.sum(),main=cluster(core),count=len(regs),tight=core.sum()/broad.sum(),
        peak=a.max(),strong=(a[core]>.99).mean(),ctx=c.max(),ctop=align.max(),
        cmean=align.mean(),cfrac=(align>=.5).mean(),cbest=f[:,5].max(),
        elong=f[:,0].max(),fill=f[:,1].max(),edge=near[core].mean(),least_edge=f[:,2].min(),
        paper=paper[core].mean(),rim=paper[ring].mean() if ring.any() else 0,
        blade=green[ring].mean() if ring.any() else 0,
        luma=qlum[1],span=qlum[2]-qlum[0],shade=ref-qlum[0],contrast=ref-qlum[1],
        paper_delta=np.median(lum[paper&ring])-ref if (paper&ring).sum()>24 else 0,
        cold=lo,warm=med,hot=hi,delta=med-np.median(warmth[local]),
        bestwarm=f[:,3].max(),bestred=f[:,4].max(),chroma=np.median(yellow[core]),
        peakwarm=warmth[broad].max(),red=cluster(red&core),gray=cluster(gray&core),
        deep=cluster(dark&core),inner=cluster(red&core&~near),
    )

GROUPS=(
    'area main count tight peak strong ctx cmean cfrac cbest',
    'elong fill edge least_edge paper rim blade paper_delta',
    'luma span shade contrast cold warm hot delta bestred chroma peakwarm',
    'red gray deep inner')
def matrix(rows):
    cols=[]
    for block in GROUPS:
        part=[]
        for name in block.split():
            z=np.array([float(r[name]) for r in rows],float)
            if name in ('area','main','count','red','gray','deep','inner'):
                z=np.log1p(z)
            if name in ('peak','ctx'):
                z=-np.log(np.maximum(1e-5,1-z))
            part.append(z)
        cols.append(np.stack(part,axis=1))
    return cols

def fit(rows):
    y=np.array([int(r['target']) for r in rows],bool)
    w=np.where(y,.5/y.sum(),.5/(~y).sum())
    weights={'y':y}
    for i,x in enumerate(matrix(rows)):
        mu=w@x
        sd=np.sqrt(w@((x-mu)**2)).clip(.05)
        weights['scale'+str(i)]=sd
        weights['z'+str(i)]=x/sd
    return weights

def distances(w,rows):
    d=[]
    for i,x in enumerate(matrix(rows)):
        z=x/w['scale'+str(i)]
        d.append(np.mean(np.square(z[:,None,:]-w['z'+str(i)][None,:,:]),axis=2))
    return np.sqrt(np.mean(d,axis=0)),np.sqrt(np.mean(d[1:],axis=0))

def decision(r,w):
    full,visual=distances(w,[r])
    nd,pd=float(full[:,~w['y']].min()),float(full[:,w['y']].min())
    nv,pv=float(visual[:,~w['y']].min()),float(visual[:,w['y']].min())
    # Maximum of normalized risk terms. Each must be strictly below one.
    risks=dict(support=r['area']/1024,context=r['ctx']/.925,aligned=r['cbest']/.70,
        internal_red=r['inner']/48,internal_dark=r['deep']/32,internal_gray=r['gray']/32,
        warm=r['hot']/32,nearest=nd/.75,separation=.70/max(pd,1e-6),
        ratio=nd/max(.80*pd,1e-6),visual=nv/max(.85*pv,1e-6))
    key=max(risks,key=risks.get)
    return ('veto' if risks[key]<1 else key),float(risks[key])


def load():
    lock=json.loads((HERE/'locked.json').read_text())
    for path in ('safe_guard.py','prototypes.npz'):
        if sha(HERE/path)!=lock['sha256'][path]:raise ValueError('Digest mismatch for '+path)
    with np.load(HERE/'prototypes.npz',allow_pickle=False) as z:
        return dict(z)

def assess(im,a,c,mask128,params):
    """Return reason and repeated photo-level score for legacy scoring compatibility."""
    n=len(proposals(mask128))
    if not n: raise ValueError('Expected active alert')
    if not np.isfinite(a).all() or not np.isfinite(c).all() or not (a>=.90).any():
        return 'invalid',[float('inf')]*n
    row=describe(im,a,c,mask128)
    reason,score=decision(row,params)
    return reason,[score]*n

