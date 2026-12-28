"""Estimate cross-view overlap for human duplicate review only. Never emit labels."""
from build import *
import cv2 as cv,itertools
from collections import defaultdict
cv.setNumThreads(1);cv.setRNGSeed(2468)
groups=defaultdict(list)
ds={r["id"]:group(r) for r in csv.DictReader(open(BASE/'downloads.csv',encoding='utf8'))}
finder=cv.SIFT_create(nfeatures=2200,contrastThreshold=.015)
for file in sorted(Path('annotations').glob('[A-F].json')):
    for r in json.loads(file.read_text(encoding='utf-8-sig')):
        if not r['leaves']:continue
        k=r['id']
        a,b=finder.detectAndCompute(cv.imread('queue/'+k+'.jpg',0),None)
        groups[ds[k]].append((k,np.float32([v.pt for v in a]),np.sqrt(b/np.maximum(1,b.sum(1,keepdims=True))),r['leaves']))
out=[]
for g in groups.values():
    for (a,x,d,l),(b,y,e,m) in itertools.combinations(g,2):
        hits=cv.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=48)).knnMatch(d,e,k=2)
        ok=[t for t,u in hits if t.distance<0.76*u.distance]
        if len(ok)<6:continue
        p=x[[t.queryIdx for t in ok]];q=y[[t.trainIdx for t in ok]]
        mat,v=cv.findHomography(p,q,cv.RANSAC,5)
        if mat is None or v.sum()<6:continue
        for i,s in enumerate(l,1):
            z=Polygon(cv.perspectiveTransform(np.float32([s['xy']]),mat)[0])
            if not z.is_valid:continue
            for j,t in enumerate(m,1):
                other=Polygon(t['xy'])
                overlap=z.intersection(other).area
                iou=overlap/(z.area+other.area-overlap)
                if iou>.17:
                    out.append(dict(left=a+'_'+str(i),right=b+'_'+str(j),iou=round(iou,3),inliers=int(v.sum())))
out.sort(key=lambda r:-r['iou'])
if out:save(BASE/'projected.csv',out)
for r in out:print(*r.values())
