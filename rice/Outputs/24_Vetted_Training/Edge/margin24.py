"""Features of a 128px trigger computed on 256px cells. RGB follows Round 13 pooling."""
from pathlib import Path
import sys
EDGE=Path(__file__).resolve().parent
sys.path.insert(0,str(EDGE.parent/'Training'))
from verifier import *
from PIL import ImageOps
def cues(rgb,m):
    yy,xx=np.nonzero(m)
    sl=np.s_[max(0,yy.min()-13):yy.max()+14,max(0,xx.min()-13):xx.max()+14]
    inside=m[sl]
    y,x=np.nonzero(inside)
    near=ndi.maximum_filter(inside,11,mode='constant')&~inside
    far=ndi.maximum_filter(inside,25,mode='constant')&~(near|inside)
    r,g,b=rgb[sl].transpose(2,0,1)
    chroma=rgb[sl].max(axis=2)-rgb[sl].min(axis=2)
    lum=(r+2*g+b)/4
    neutral=(lum>125)&(chroma<28)
    green=(g-r>5)&(g-b>10)
    pigment=(r-g>12)&(r-b>18)
    def fraction(u,v):return float(u[v].mean()) if v.any() else 0.
    def sep():
        # Angle-independent side separation of green vs neutral areas
        # around the trigger.
        def direction(mask):
            y1,x1=np.nonzero(mask&near)
            if len(y1)==0:return np.zeros(2)
            d=np.stack([y1-y.mean(),x1-x.mean()])
            return (d/np.maximum(np.linalg.norm(d,axis=0),1)).mean(axis=1)
        return float(np.linalg.norm(direction(green)-direction(neutral)))
    return dict(neutral=fraction(neutral,inside),nw=fraction(neutral,near),outer=fraction(neutral,far),green=fraction(green,near),
        separation=sep(),brown=fraction(pigment,inside),warm=float(np.percentile((r-g)[inside],95)),
        peak=float(ndi.uniform_filter(r-g,2)[inside].max()),dark=fraction(lum<75,inside),chroma=float(chroma[inside].mean()))
def negative():
    f=OUT/'22_FP_Review'
    for r in read(ROOT/'Split/train.csv'):
        assert sha(f/r['mask'])==r['mask_sha256'] and sha(f/r['image'])==r['image_sha256']
        with Image.open(f/r['image']) as im: rgb=rgb256(ImageOps.exif_transpose(im).convert('RGB'))
        m=expand(np.asarray(Image.open(f/r['mask']).convert('L'))>127)
        yield r,rgb,m
if __name__=='__main__':
    rows=[]
    for r,rgb,m in negative():
        rows.append(dict(id=r['region_id'],category=r['category'],**cues(rgb,m)))
    save(EDGE/'fit_cues.csv',rows)
