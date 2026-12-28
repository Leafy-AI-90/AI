"""Native-resolution support model. Ignore unlabeled pixels. Fit before scoring the audit."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pair_data import *
from PIL import ImageOps
from sklearn.ensemble import ExtraTreesClassifier
import sklearn, joblib
W=Path(__file__).resolve().parent
PHOTOS={r['image_id']:r for r in read(I/'photos.csv')}
SOURCES={r['id']:O/'02_Sources/JournalData'/r['path'] for r in read(O/'09_Reviewed/Benchmark/res512_screen.csv')}
RGB={r['id']:r['rgb_sha'] for r in read(O/'20_Multileaf/Benchmark/controls.csv') if r['group']=='screen'}
N_DRAW=384
LOCK=W/'locked.json'


def image(uid):
    with Image.open(SOURCES[uid]) as src:
        im=ImageOps.exif_transpose(src).convert('RGB')
    rgb=np.asarray(im)
    assert hashlib.sha256(rgb.tobytes()).hexdigest()==RGB[uid],uid
    return rgb


def label(uid,shape):
    if uid not in PHOTOS: return np.full(shape,255,np.uint8)
    row=PHOTOS[uid]
    p=O.parent/row['mask_path']
    assert sha(p)==row['mask_sha256'] and sha(SOURCES[uid])==row['image_sha256']
    with Image.open(p) as im:
        a=np.asarray(im)
    assert a.shape==shape and set(np.unique(a))<={0,1,255}
    return a.copy()


def upscale(lm,shape):
    return np.asarray(Image.fromarray(lm.astype('uint16')).resize(shape[::-1],Image.Resampling.NEAREST))


def pixel_features(rgb,y,x):
    # Sample native pixels and four rings. Direction statistics are rotation and reflection invariant.
    h,w=rgb.shape[:2]
    y,x=y.astype(np.int32),x.astype(np.int32)
    def bands(y,x):
        r,g,b=rgb[y,x].astype(np.float32).transpose(2,0,1)
        return np.stack((r-g,g-b,g,(r-g)/(r+g+1)),axis=-1)
    center=bands(y[:,None],x[:,None])[:,0]
    z=[center]
    directions=np.array([(i,j) for i in (-1,0,1) for j in (-1,0,1) if i or j])
    for dy,dx in [(1,1)]+[(max(1,round(h*s/512)),max(1,round(w*s/512))) for s in (2,6,16)]:
        ring=bands(np.clip(y[:,None]+dy*directions[:,0],0,h-1),np.clip(x[:,None]+dx*directions[:,1],0,w-1))
        z.extend([ring.mean(1)-center,ring.std(1),ring.min(1)-center,ring.max(1)-center])
        z.append(((ring[:,:,0]<-3)&(ring[:,:,1]>9)).mean(1)[:,None])
    return np.column_stack(z).astype(np.float32)


def choose(indices,cap=N_DRAW):
    # Deterministic systematic sampling, same rule for every photo.
    return indices[np.linspace(0,len(indices)-1,min(cap,len(indices)),dtype=int)]


def samples(rgb,indices):
    return pixel_features(rgb,*np.unravel_index(indices,rgb.shape[:2]))


def train_data():
    roles,labels=targets()
    ledger=[]; xx=[]; yy=[]; gg=[]; vv=[]; vr=[]
    with np.load(C/'reviewed.npz') as d:
        for uid,lm in zip(d['ids'].tolist(),d['labelmap'],strict=True):
            active={k:labels[f'{uid}-R{k:02}'] for k in range(1,lm.max()+1) if f'{uid}-R{k:02}' in labels}
            if not active: continue
            rgb=image(uid)
            dims=rgb.shape[:2]
            group=roles[uid]['group_id']
            native=upscale(lm,dims)
            truth=label(uid,dims)
            for k,(cls,source) in active.items():
                if source=='original':
                    assert (truth[native==k]==255).all()
                    truth[native==k]=0
                support=choose(np.flatnonzero(native==k))
                vv.append(samples(rgb,support))
                vr.append(dict(id=uid,group=group,region_id=f'{uid}-R{k:02}',target=cls,pool=source))
            assert {int(v) for v in np.unique(truth) if v!=255}=={v[0] for v in active.values()}
            for cls in (0,1):
                ix=np.flatnonzero(truth==cls)
                if not len(ix): continue
                selected=choose(ix)
                xx.append(samples(rgb,selected))
                yy.extend([cls]*len(selected)); gg.extend([group]*len(selected))
                ledger.append(dict(id=uid,group=group,fold=partition(group),target=cls,
                    known_pixels=len(ix),sampled=len(selected),source='review' if uid in PHOTOS else 'original'))
    write(W/'pixels.csv',ledger)
    return np.vstack(xx),np.array(yy),np.array(gg),vv,vr


def model():
    return ExtraTreesClassifier(n_estimators=96,random_state=117,min_samples_leaf=12,
        max_features='sqrt',n_jobs=2,class_weight='balanced')


def predict(m,x):
    return m.predict_proba(x)[:,1]


def support(m,xlist):
    p=predict(m,np.vstack(xlist))
    return np.array([np.quantile(q,.90) for q in np.split(p,np.cumsum([len(x) for x in xlist])[:-1])])


def train_native():
    assert not LOCK.exists()
    x,y,g,views,vr=train_data()
    fold=np.array([partition(k) for k in g])
    region_fold=np.array([partition(k['group']) for k in vr])
    oof=np.zeros(len(x)); rv=np.zeros(len(vr))
    for k in range(5):
        tr=fold!=k
        assert not set(g[tr])&set(g[~tr])
        m=model().fit(x[tr],y[tr])
        oof[~tr]=predict(m,x[~tr])
        rv[region_fold==k]=support(m,[v for f,v in zip(region_fold,views) if f==k])
    m=model().fit(x,y)
    v=support(m,views)
    c=np.array([r['target'] for r in vr])
    # Separate localization and whole-photo policies. No screen or audit outcomes used.
    cutoff=float(.9*min(v[c==1].min(),rv[c==1].min()))
    pixel=float(np.quantile(oof[y==1],.01))
    for r,a,b in zip(vr,rv,v):
        r.update(oof=a,fit=b)
    write(W/'oof.csv',vr)
    joblib.dump(m,W/'forest.joblib',compress=3)
    paths=[W/'native.py',W/'forest.joblib',W/'oof.csv',W/'pixels.csv',H/'pair_data.py',S/'train.csv',S/'eval.csv',I/'cases.csv',I/'photos.csv',C/'reviewed.npz']
    lock=dict(algorithm='ExtraTrees',seed=117,trees=96,sklearn=sklearn.__version__,
        training_groups=len(set(g)),training_pixels=len(y),sampled_positives=int(y.sum()),
        region_cutoff=cutoff,pixel_cutoff=pixel,
        policy='Per alert use the 90th percentile of up to 384 native pixel scores. Veto only if all alerts fall below 90% of minimum positive support in fitting and grouped validation.',
        oof_sampled_positive_retained=float(np.mean(oof[y==1]>=pixel)),oof_sampled_negative_removed=float(np.mean(oof[y==0]<pixel)),
        oof_negative_regions_low=int(np.sum(rv[c==0]<cutoff)),oof_positive_regions_low=int(np.sum(rv[c==1]<cutoff)),
        inputs={p.relative_to(O).as_posix():sha(p) for p in paths})
    save(LOCK,lock)
    print({k:v for k,v in lock.items() if k!='inputs'})


def load():
    lock=json.loads(LOCK.read_text())
    for p,digest in lock['inputs'].items():
        assert sha(O/p)==digest,p
    m=joblib.load(W/'forest.joblib')
    m.n_jobs=1
    return m,lock


if __name__=='__main__':
    train_native()

