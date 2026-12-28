"""Spatial development diagnostic. Reads only development images, labels and cached maps."""
from pathlib import Path
import sys
from collections import Counter, defaultdict
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/'Refinement'))
from dev_data import dev, score, read, filtered
from spatial import _flag, refine


def data():
    cache = ROOT.parent/'13_Hard_Negatives/Training/cache'
    rr = read(cache/'dev.csv')
    a = np.load(cache/'dev_teacher.npy', mmap_mode='r')
    b = np.load(ROOT/'Training/cache/dev_student.npy', mmap_mode='r')
    for j,(r,im,_,c,y) in enumerate(dev()):
        assert r['id']==rr[j]['id'] and r['sha']==rr[j]['sha']
        for side in (128,512):
            base=filtered(a[j],c,im,side)[0]
            yield j, r['label'], im,a[j],c,b[j],side,base,y[side]


def measure():
    stats = defaultdict(Counter)
    for j,kind,im,a,c,b,side,base,y in data():
        seen={}
        pred = refine(im,a,c,b,side,base.copy())
        assert pred.shape == base.shape and pred.dtype == np.bool_
        for key,x in [('original',base),('spatial',pred)]:
            if side==128:
                assert _flag(base)==_flag(x)
            if kind!='Blast':
                stats[side,key].update(other=int(x.sum()),other_marks=int((x&y).sum()))
                continue
            if x.tobytes() not in seen:
                seen[x.tobytes()] = score(y,x)
            m,h,small = seen[x.tobytes()]
            if key == 'original':
                prior=h
            stats[side,key].update(**m, lost=len(prior-h),gain=len(h-prior),small_lost=len((prior-h)&small),
                                   small_count=len(small))
    print("side method iou bf hits small_hits lost_small unmatched splits merges holes other_pixels other_marked lost gain small_count targets")
    for (s,name),m in sorted(stats.items()):
        prec,rec=m["yp"]/m["ep"],m["py"]/m["ey"]
        iou=m['tp']/(m['tp']+m['fp']+m['fn'])
        bf=2*prec*rec/(prec+rec)
        print(s,name,round(iou,5),round(bf,5),*[m[k] for k in ('hits','small_hits','small_lost','unmatched','splits','merges','holes','other','other_marks','lost','gain','small_count','targets')])
    return stats

if __name__=='__main__':
    measure()
