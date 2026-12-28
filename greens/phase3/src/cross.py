"""Find possible repeated blades across views using image matches. No labels generated."""
from pathlib import Path
import sys,itertools,json,csv
from collections import defaultdict
from PIL import Image,ImageDraw,ImageOps
import numpy as np
sys.path.insert(0,str(Path('../audit/.deps').resolve()))
import cv2 as cv
from shapely.geometry import Polygon
from shapely import contains_xy
from assemble import read
cv.setNumThreads(1);cv.setRNGSeed(37)
lookup={m['id']:m['group'] for m in read('../phase2/review/drafts.json')['photos']}
items={p['id']:{'O'+str(l['id']):l for l in p['leaves']} for p in read('data/review.json')['photos']}
for file in sorted(Path('annotations').glob('[ABC].json')):
    for p in read(file):
        items[p['id']].update({'N'+str(i):l for i,l in enumerate(p['leaves'],1)})
if '--interim' in sys.argv and not Path('annotations/C.json').exists():
    for f in Path('annotations/C_work').glob('set*.json'):
        for p in read(f):items[p['id']].update({'N'+str(i):l for i,l in enumerate(p['leaves'],1)})
groups=defaultdict(list)
def filename(k):return '../phase2/queue/'+k+'.jpg'
det=cv.SIFT_create(nfeatures=2000,contrastThreshold=.016)
for k,g in lookup.items():
    if list(lookup.values()).count(g)<2:continue
    path=Path('guides')/(k+'.npz')
    if not path.exists():
        a,b=det.detectAndCompute(cv.imread(filename(k),0),None)
        np.savez(path,x=np.float32([v.pt for v in a]),d=np.sqrt(b/np.maximum(1,b.sum(1,keepdims=True))))
    f=np.load(path)
    groups[g].append((k,f['x'],f['d']))
def pair(a,b):
    return a.startswith('N') or b.startswith('N')
def collect():
    out=[]
    for g in groups.values():
        for (a,x,d),(b,y,e) in itertools.combinations(g,2):
            if not any(i.startswith('N') for i in [*items[a],*items[b]]):continue
            hits=cv.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=40)).knnMatch(d,e,k=2)
            ok=[t for t,u in hits if t.distance<.78*u.distance]
            if len(ok)<5:continue
            p=x[[t.queryIdx for t in ok]];q=y[[t.trainIdx for t in ok]]
            mat,v=cv.findHomography(p,q,cv.RANSAC,5)
            bs={j:Polygon(l['xy']) for j,l in items[b].items()}
            for i,s in items[a].items():
                h=Polygon(s['xy'])
                u=contains_xy(h,p[:,0],p[:,1])
                z=None
                if mat is not None and v.sum()>=6:
                    z=Polygon(cv.perspectiveTransform(np.float32([s['xy']]),mat)[0])
                    if not z.is_valid:z=None
                for j,t in bs.items():
                    if not pair(i,j):continue
                    common=int((u&contains_xy(t,q[:,0],q[:,1])).sum()) if u.sum()>=3 else 0
                    overlap=z.intersection(t).area if z is not None else 0
                    iou=overlap/(z.area+t.area-overlap) if overlap else 0
                    if common>=3 or iou>.22:
                        out.append(dict(left=a+'_'+i,right=b+'_'+j,iou=round(iou,3),matches=common,inliers=int(v.sum()) if v is not None else 0))
    out.sort(key=lambda r:(-r['matches'],-r['iou']))
    with open('guides/pairs.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['left','right','iou','matches','inliers'])
        writer.writeheader();writer.writerows(out)
    print('Candidate pairs',len(out))
    for i,r in enumerate(out):print(i,*r.values())
    for start in range(0,len(out),8):
        grid=Image.new('RGB',(720,176*min(8,len(out)-start)),'white')
        for n,r in enumerate(out[start:start+8]):
            for j,name in enumerate([r['left'],r['right']]):
                k,key=name.split('_')
                im=Image.open(filename(k)).convert('RGB')
                pts=list(map(tuple,items[k][key]['xy']))
                ImageDraw.Draw(im).line(pts+pts[:1],fill='yellow',width=1)
                a,b=zip(*pts)
                box=(max(0,min(a)-30),max(0,min(b)-30),min(im.width,max(a)+30),min(im.height,max(b)+30))
                im=ImageOps.contain(im.crop(box),(358,156))
                grid.paste(im,(j*360,176*n))
                ImageDraw.Draw(grid).text((j*360,176*n+156),str(n+start)+' '+name,fill='black')
        grid.save('guides/pairs'+str(start)+'.jpg',quality=94)
if __name__=='__main__':collect()
