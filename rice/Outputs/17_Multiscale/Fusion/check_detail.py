"""Check candidate support on training data, ignoring unlabelled partial areas."""
from samples import *
from tiles import candidate
from instances import separate
from proposals import proposals
from scipy.ndimage import find_objects


def run():
    roster={r["id"]:r for r in read(HERE.parent/"Training/logs/roster.csv")}
    with np.load(HERE/"training_views.npz") as data:
        pos={uid:i for i,uid in enumerate(data["ids"])}
        zooms,cs,bs=data["zoom"],data["context"],data["boundary"]
    rows=[]
    _,adjust=candidate.modules()
    for r,im,a,y in training(lambda r,p:r["id"] in pos):
        uid=r["id"]
        j=pos[uid]
        assert roster[uid]["role"]=="fit"
        im=im.convert("RGB")
        z,c,b=zooms[j],cs[j],bs[j]
        for side in (128,512):
            mask=y if side==512 else np.asarray(Image.fromarray(y).resize((128,128),Image.Resampling.NEAREST))
            gt,n=label(mask,N)
            area=np.bincount(gt.ravel())
            base=candidate.filtered(a,c,im,side)[0]
            spatial=separate(base,adjust(im,a,c,b,side,base=base.copy()))
            for box,local,f in proposals(im,z,spatial|base,a,c):
                hits=np.bincount(gt[box][local],minlength=n+1)
                iou=hits[1:]/(area[1:]+local.sum()-hits[1:])
                if r["kind"]=="approved" and not iou.max(initial=0):
                    continue
                rows.append(dict(id=uid,side=side,kind=r["kind"],target=int(iou.argmax()+1),
                    iou=float(iou.max()),**f))
    save("detail_candidates.csv",rows)
    for s in (128,512):
        sub=[r for r in rows if r["side"]==s]
        print(s,len(sub))
        for r in sorted(sub,key=lambda r:-r["iou"])[:30]:
            print(*(round(r[k],3) if isinstance(r[k],float) else r[k] for k in ("id","area","iou","peak","prior","context","warm","contrast","shade","compact")))

if __name__=="__main__":run()
