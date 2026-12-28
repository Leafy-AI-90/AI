"""Independent recounts and click sensitivity. No checkpoint selection."""
from tap import *
import time,io,csv,json,base64,hashlib
sys.path.insert(0,str(Path('../audit/.deps').resolve()))
import cv2
from collections import defaultdict
def tree(rows):return {r['name']:r for r in rows}
def table(path):return list(csv.DictReader(open(path,encoding='utf8')))
def dataurl(image,extension):
    stream=io.BytesIO();image.save(stream,format=extension,quality=92)
    return 'data:image/'+extension.lower()+';base64,'+base64.b64encode(stream.getvalue()).decode()
def edge(m):
    a=m.astype('uint8')
    return a-cv2.erode(a,np.ones((3,3),'uint8'),borderType=cv2.BORDER_CONSTANT,borderValue=0)
def boundary(p,t):
    a,b=edge(p),edge(t)
    def close(x,y):
        dist=cv2.distanceTransform(1-y,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        return (x*(dist<=3)).sum()/max(1,x.sum())
    pr,rc=close(a,b),close(b,a)
    return float(2*pr*rc/max(1e-9,pr+rc))
@torch.no_grad()
def main():
    torch.set_num_threads(4);cv2.setNumThreads(1)
    run=Path('runs/grouped96')
    m=load_model(run/'decoder.safetensors');enc=backbone()
    reviewed=json.loads(Path('data/review.json').read_text())
    labels={p['id']+'_'+str(l['id']):l for p in reviewed['photos'] for l in p['leaves'] if l['state']=='accept'}
    rows=tree(table('data/manifest.csv'))
    assert labels.keys()==rows.keys()
    t={k for k,v in rows.items() if v['split']=='train'}
    assert t==set((run/'fit.txt').read_text().splitlines())
    cases=table(run/'counts.csv')
    assert set(tree(cases))==set(rows)-t
    assert not {rows[k]['group'] for k in t}&{r['group'] for r in cases}
    assets={};out=[];tests=[];cache={};results=[]
    for row in cases:
        k=row['name'];r=rows[k];photo=r['photo']
        gt=np.asarray(Image.open('data/masks/'+k+'.png'))>0
        p=np.asarray(Image.open(run/'predictions'/(k+'.png')))>0
        assert gt.shape==p.shape
        h,w=gt.shape
        tp=int(np.logical_and(gt,p).sum());fp=int(p.sum())-tp;fn=int(gt.sum())-tp
        assert (tp,fp,fn)==tuple(int(row[v]) for v in ['tp','fp','fn'])
        idx=labels[k]['tap'];assert gt[idx[1],idx[0]]
        if photo not in cache:
            im=ImageOps.exif_transpose(Image.open('../phase2/photos/'+photo+'.jpg')).convert('RGB')
            assets[photo]=dataurl(im.resize((w,h),Image.Resampling.LANCZOS),'JPEG')
            cache[photo]=(im,features(enc,rgb(im)[None]))
        im,maps=cache[photo];x,y,u,v=letterbox(im)
        def predict(a,b):
            g=prompt(torch.tensor([[(x+(a+.5)*(u-x)/w)/N,(y+(b+.5)*(v-y)/h)/N]],dtype=torch.float32))
            prob=m(maps,g).sigmoid()[0,0].numpy()
            return np.asarray(Image.fromarray(prob).crop((x,y,u,v)).resize((w,h),Image.Resampling.BILINEAR))>=.5
        replay=predict(*idx)
        diff=int((replay!=p).sum())
        assert diff<=10,(k,diff)
        cx,cy=idx
        # Four deterministic, off-centre taps on cardinal rays within the same mask.
        alt=[]
        for dx,dy in [(0,1),(0,-1),(1,0),(-1,0)]:
            a,b=cx,cy;step=0
            while 0<=a<w and 0<=b<h and gt[b,a]:
                a+=dx;b+=dy;step+=1
            n=round(.65*(step-1));a=cx+dx*n;b=cy+dy*n
            assert n>0 and gt[b,a]
            q=predict(a,b)
            val=float(np.logical_and(q,gt).sum()/np.logical_or(q,gt).sum())
            alt.append(val);tests.append(dict(name=k,x=a,y=b,iou=val,tap_hit=int(q[b,a])))
        details=dict(name=k,boundary_f1=boundary(p,gt),offset_iou=float(np.mean(alt)),replay_pixels_different=diff)
        results.append(details)
        overlay=np.zeros((h,w,4),dtype=np.uint8)
        overlay[p&gt]=[58,218,145,105];overlay[p&~gt]=[255,110,72,168];overlay[gt&~p]=[71,168,255,174]
        overlay[edge(gt)>0]=[190,223,255,255];overlay[edge(p)>0]=[255,236,126,255]
        out.append(dict(**row,**{a:b for a,b in details.items() if a!='name'},photo=photo,tap=idx,width=w,height=h,mask=dataurl(Image.fromarray(overlay),'PNG'),credit=r['credit']+' · '+r['license'],source=r['page']))
    for file,ls in [('offset_taps',tests),('boundary',results)]:
        with (run/(file+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(ls[0]));writer.writeheader();writer.writerows(ls)
    stats=json.loads((run/'metrics.json').read_text())
    assert abs(np.mean([float(r['iou']) for r in cases])-stats['leaf_mean']['iou'])<1e-10
    diag=dict(boundary_f1_mean=float(np.mean([r['boundary_f1'] for r in results])),offset_iou_mean=float(np.mean([r['iou'] for r in tests])),offset_hits=sum(r['tap_hit'] for r in tests),offset_count=len(tests),replay_pixel_differences=sum(r['replay_pixels_different'] for r in results))
    print(diag)
    (run/'diagnostics.json').write_text(json.dumps(diag,indent=2))
    data=json.dumps(dict(assets=assets,cases=out,stats=stats,extra=diag)).replace('<',r'\u003c')
    Path('review/Validation.html').write_text(Path('src/validation.html').read_text(encoding='utf-8-sig').replace('__REPORT__',data),encoding='utf8')
if __name__=='__main__':main()
