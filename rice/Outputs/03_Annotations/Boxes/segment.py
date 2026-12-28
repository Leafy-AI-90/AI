"""CPU-only visual candidate finder. All raw output is unreviewed pseudo-label."""
from source import *
from scipy import ndimage as ndi
from collections import Counter
import json
import time
N=384
def rotate(b,k):
    x,y,X,Y=b
    for _ in range(k):x,y,X,Y=N-Y,x,N-y,X
    return x,y,X,Y

def find(score,green,b):
    x,y,X,Y=b
    w,h=X-x,Y-y
    m=4
    a,c=max(0,x-m),max(0,y-m)
    patch=score[c:Y+m,a:X+m]
    g=green[c:Y+m,a:X+m]
    u,v=x-a,y-c
    roi=patch[v:v+h,u:u+w]
    if min(w,h)<4:return 0,None
    med=float(np.median(roi))
    peak=float(np.percentile(roi,94))
    # Require a warm/dark anomaly relative to the leaf, not proximity to a box alone.
    if peak<11:return 0,None
    threshold=max(8, .31*peak, min(20,.55*med))
    binary=patch>threshold
    lab,n=ndi.label(binary,np.ones((3,3)))
    if n==0:return 0,None
    best=0
    candidate=None
    for i,loc in enumerate(ndi.find_objects(lab),1):
        sy,sx=loc
        if sx.stop-sx.start<3 or sy.stop-sy.start<3:continue
        yy,xx=np.nonzero(lab[loc]==i)
        yy+=sy.start;xx+=sx.start
        size=len(xx)
        if size<max(7,.018*w*h) or size>.72*w*h:continue
        if np.mean((xx>=u)&(xx<u+w)&(yy>=v)&(yy<v+h))<.87:continue
        dist=((np.mean(xx)-u-w/2)/w)**2+((np.mean(yy)-v-h/2)/h)**2
        if dist>.18:continue
        obj=lab==i
        # Fill only holes enclosed by the candidate, including pale lesion interiors.
        obj=ndi.binary_fill_holes(obj)
        if obj.sum()>.77*w*h:continue
        ring=ndi.binary_dilation(obj,iterations=4)&~obj
        if ring.sum()<6:continue
        leaf=float(np.mean(g[ring]>2))
        contrast=float(np.mean(patch[yy,xx])-np.median(patch[ring]))
        if contrast<9 or leaf<.22:continue
        border=np.mean((xx==0)|(xx==patch.shape[1]-1)|(yy==0)|(yy==patch.shape[0]-1))
        quality=(min(1,contrast/46)*(.35+.65*leaf)*np.exp(-5*dist)*
                 min(1,size/(.14*w*h))*min(1,size/42)*max(.1,1-7*border))
        if quality>best:
            best=quality
            candidate=(a,c,obj)
    return best,candidate

def segment(im,boxes):
    red,green,blue=np.asarray(im,dtype='float32').transpose(2,0,1)
    chroma=ndi.gaussian_filter(red-green,.7)
    dark=ndi.uniform_filter(green,23)-green
    # Warm chromaticity plus local green-channel loss. Suppress green tissue and neutral shadows.
    score=ndi.gaussian_filter(chroma+.28*np.clip(dark,-12,55),.65)
    variants=[]
    for k in range(4):
        result=[find(score,-chroma,rotate(b,k)) for b in boxes]
        q=sorted([v for v,_ in result],reverse=True)
        variants.append((sum(q[:4])/min(4,len(q)) if q else 0,k,result))
    variants.sort(reverse=True,key=lambda x:x[0])
    value,k,res=variants[0]
    gap=value-variants[1][0]
    ambiguous=gap<.075 or value<.14
    mask=np.zeros((N,N),bool)
    best=None
    hits=[]
    for j,(q,part) in enumerate(res):
        if part is None or q<.095:continue
        a,c,obj=part
        hh,ww=obj.shape
        roi=mask[c:c+hh,a:a+ww]
        roi|=obj
        ys,xs=np.nonzero(obj)
        hits.append(j+1)
        if best is None or q>best[0]:
            best=[round(float(q),5),j+1,int(a+(xs.min()+xs.max())//2),int(c+(ys.min()+ys.max())//2),int(xs.max()-xs.min()+1),int(ys.max()-ys.min()+1)]
    for b in boxes:
        x,y,X,Y=rotate(b,k)
        if mask[y:Y,x:X].all():
            mask[y:Y,x:X]=False
    return mask,dict(angle_cw=90*k,ambiguous=bool(ambiguous),orientation_scores=[round(float(t[0]),4) for t in sorted(variants,key=lambda x:x[1])],gap=round(float(gap),4),hits=hits,best=best)

def overlay(im,mask):
    edge=ndi.binary_dilation(mask)&~mask
    a=np.array(im)
    a[edge]=[255,35,170]
    return Image.fromarray(a)

def main():
    start=time.time()
    for folder in ('photos','pseudo','sheets'): (ROOT/folder).mkdir(exist_ok=True)
    Image.new('L',(N,N),255).save('ignore_all.png')
    seen={}
    rows=[]
    for i,(r,im,boxes,blob) in enumerate(read()):
        ident=r['id']
        assert im.size==(N,N)
        mask,info=segment(im,boxes)
        r.update(info)
        r['duplicate_of']=seen.setdefault(r['original_sha256'],ident)
        if r['duplicate_of']==ident:r['duplicate_of']=''
        r['pixels']=int(mask.sum())
        (ROOT/'photos'/(ident+'.jpg')).write_bytes(blob)
        Image.fromarray(mask.astype('uint8')*255).save(ROOT/'pseudo'/(ident+'.png'))
        r['sheet']=f'sheets/{i//20+1:03}.jpg'
        if i%20==0:
            sheet=Image.new('RGB',(4*406,5*228),'#181d23')
            draw=ImageDraw.Draw(sheet)
        xx,yy=(i%4)*406,(i%20//4)*228
        source=im.copy()
        d=ImageDraw.Draw(source)
        for b in boxes:d.rectangle(rotate(b,info['angle_cw']//90),outline='cyan',width=2)
        for j,img in enumerate((source,overlay(im,mask))):
            sheet.paste(img.resize((200,200)),(xx+j*201,yy))
        tag='?' if info['ambiguous'] else ''
        draw.text((xx+2,yy+201),f"{ident}   CW {info['angle_cw']}{tag}    hits {len(info['hits'])}/{len(boxes)}   {r['flag']} {r['duplicate_of']}",font=FONT,fill='white')
        rows.append(r)
        if i%20==19 or i==1325:
            sheet.save(r['sheet'],quality=93)
        if i%200==199:print(i+1,round(time.time()-start,2),flush=True)
    assert len(rows)==1326 and sum(int(r['boxes']) for r in rows)==4844
    Path('candidates.json').write_text(json.dumps(rows,indent=1))
    print('candidate photos',sum(r['pixels']>0 for r in rows),'orientation',Counter((r['angle_cw'],r['ambiguous']) for r in rows),'elapsed',time.time()-start)
if __name__=='__main__':main()
