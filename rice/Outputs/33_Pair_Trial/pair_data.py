"""Paired crop ablation on the historical Joint_veto screen. No detector writes."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
import hashlib, csv, io, json, sys
from collections import Counter,defaultdict
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy import ndimage as nd
from scipy.special import expit
from PIL import Image

H=Path(__file__).resolve().parent
O=H.parent
D=O/'24_Vetted_Training'
S=D/'Split'
C=O/'32_Review_Trial'
I=O/'30_Review_Import'
FIT=D/'Global/fit.npz'
SEEDS=[117,281,491]
CHECKPOINTS=(1,2,4,8,16)
ARMS=('original','updated','paired')
CONN=np.ones((3,3),bool)
if not __debug__: raise ValueError('Checks require Python without -O')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write(name,rows):
    with (H/name).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def save(name,obj):
    with (H/name).open('x',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write('\n')


def partition(group):
    return int(hashlib.sha256(('Leafy33:'+group).encode()).hexdigest()[:12],16)%5


def targets():
    roles={r['id']:r for r in read(S/'eval.csv') if r['group']=='screen'}
    groups=Counter(r['group_id'] for r in roles.values())
    excluded={r['id'] for r in roles.values() if r['role']=='audit' or groups[r['group_id']]>1}
    old={r['region_id']:(0,'original') for r in read(S/'train.csv')}
    revised={r['case_id']:(int(r['action']=='positive'),'review') for r in read(I/'cases.csv')
             if r['action']!='ignore' and r['group']=='regions' and r['image_id'] not in excluded}
    assert not set(old)&set(revised)
    labels={**old,**revised}
    assert not {r.split('-R')[0] for r in labels} & excluded
    assert len(excluded)==32 and len(old)==46
    return roles,labels


def replay():
    lock=json.loads((D/'Global/locked.json').read_text())
    assert sha(FIT)==lock['fit_cache_sha256']
    verified={r['id']:r for r in read(S/'positive_checks.csv')}
    roster={r['id']:r for r in read(O/'17_Multiscale/Training/logs/roster.csv')
            if r['role']=='fit' and r['kind'] in ('Blast','approved')}
    files={r['id']:r for r in read(O/'04_Models/encoder/training.csv')+read(O/'10_Round2/approved.csv')}
    assert len(verified)==164 and verified.keys()==roster.keys()
    assert set(verified).isdisjoint(r['id'] for r in read(S/'eval.csv'))
    assert {r['rgb_sha256'] for r in verified.values()}.isdisjoint(r['rgb_sha'] for r in read(O/'20_Multileaf/Benchmark/controls.csv'))
    audit=[]
    with ZipFile(Path.home()/'Downloads/Rice_handoff.zip') as z, np.load(FIT) as data:
        assert data['ids'].tolist()==list(roster)
        for uid,rgb,mask in zip(roster,data['rgb'],data['mask'],strict=True):
            r=roster[uid]
            assert r['sha']==verified[uid]['file_sha256']
            path=files[uid]['mask']
            raw=(O/path).read_bytes() if r['kind']=='approved' else z.read('Rice_handoff/'+path)
            if r['kind']=='approved': assert hashlib.sha256(raw).hexdigest()==files[uid]['mask_sha256']
            with Image.open(io.BytesIO(raw)) as im:
                truth=np.asarray(im.convert('L').resize((512,512),Image.Resampling.NEAREST))>127
            assert nd.label(truth,CONN)[1]==int(verified[uid]['components'])
            # Compare at native 512. The 128 mask in fit.npz is a prediction.
            lab,n=nd.label(mask,CONN)
            eligible=0
            for k in range(1,n+1):
                m=lab==k
                if m.sum()<8: continue
                overlap=(np.repeat(np.repeat(m,4,0),4,1)&truth).sum()
                if overlap < max(4, .05*16*m.sum()): continue
                eligible+=1
                yield rgb,m,dict(id=uid,region_id=f'{uid}-P{k:02}',group='fit:'+r['fold_group'],
                    target=1,pool='replay',overlap_px=int(overlap))
            audit.append(dict(id=uid,group=r['fold_group'],components=r['components'],eligible=eligible,
                              mask_sha256=hashlib.sha256(raw).hexdigest()))
    write('replay.csv',audit)


def training():
    yield from replay()
    roles,labels=targets()
    with np.load(C/'reviewed.npz') as data:
        for uid,rgb,lm in zip(data['ids'].tolist(),data['rgb'],data['labelmap'],strict=True):
            for k in range(1,lm.max()+1):
                rid=f'{uid}-R{k:02}'
                if rid not in labels: continue
                y,pool=labels.pop(rid)
                yield rgb,lm==k,dict(id=uid,region_id=rid,group=roles[uid]['group_id'],target=y,pool=pool,overlap_px='')
    assert not labels


def view(rgb,m):
    # Native detail with a 28-pixel collar for adjacent blade and background.
    y,x=np.where(m)
    a,b=max(0,y.min()*4-28),min(512,y.max()*4+32)
    c,d=max(0,x.min()*4-28),min(512,x.max()*4+32)
    img=rgb[a:b,c:d].astype(np.float32)
    mask=m[a//4:b//4,c//4:d//4].repeat(4,0).repeat(4,1)
    return img,mask


def features(img,mask):
    # Training and evaluation both measure support on the detector's 128-cell grid.
    r,g,b=img.transpose(2,0,1)
    warm=r-g
    yellow=g-b
    leaf=(g-r>3)&(yellow>9)
    near=nd.maximum_filter(mask,13)&~mask
    outer=nd.maximum_filter(mask,45)&~near&~mask
    if not near.any(): near=mask
    if not outer.any(): outer=near
    y,x=np.where(mask)
    l1,l2=np.linalg.eigvalsh(np.cov([y,x]))
    z=[np.log(mask.sum()),leaf[outer].mean(),leaf[near].mean(),leaf[mask].mean(),
       np.log((l2+1)/(l1+1)),mask.sum()/((np.ptp(y)+1)*(np.ptp(x)+1))]
    for v in [warm,yellow,g,nd.uniform_filter(warm,5),np.abs(nd.gaussian_laplace(g,1.15))]:
        core=v[mask]
        lo,med,hi=np.percentile(core,[10,50,95])
        z.extend((lo,med,hi,hi-lo,core.std(),med-np.median(v[near]),hi-np.median(v[outer])))
    z.extend(((warm[mask]>0).mean(),(warm[mask]>10).mean(),(warm[near]>8).mean(),
              ((r[mask]>160)&(yellow[mask]<10)).mean()))
    return np.array(z,dtype=float)


def augment(img,mask,key):
    # Aligned views. Keep support in frame and vary its alignment to 4x4 blocks.
    rng=np.random.default_rng(key)
    rot=rng.integers(4)
    if rng.integers(2):
        img,mask=img[::-1],mask[::-1]
    img,mask=np.rot90(img,rot),np.rot90(mask,rot)
    iy,ix=np.where(mask)
    dy,dx=(int(np.clip(rng.integers(-2,3),-v.min(),size-v.max()-1)) for v,size in zip((iy,ix),mask.shape))
    shifted=np.roll(mask,(dy,dx),(0,1))
    aligned=np.roll(img,(dy,dx),(0,1))
    if dy: aligned[:dy if dy>0 else 0]=img[:dy if dy>0 else 0]
    if dy<0: aligned[dy:]=img[dy:]
    if dx>0: aligned[:,:dx]=img[:,:dx]
    if dx<0: aligned[:,dx:]=img[:,dx:]
    h,w=mask.shape
    cell=shifted.reshape(h//4,4,w//4,4).sum((1,3)) >= 8
    return aligned,cell.repeat(4,0).repeat(4,1) if cell.any() else shifted


def cache():
    ledger=[]; feat=[]
    for i,(rgb,m,meta) in enumerate(training()):
        v=view(rgb,m)
        f=np.stack([features(*v)]+[features(*augment(*v,seed+i*1000)) for seed in SEEDS])
        assert np.isfinite(f).all()
        feat.append(f)
        ledger.append(dict(**meta,fold=partition(meta['group']),area=int(m.sum()),leaf_fraction=f[0,1]))
    write('training.csv',ledger)
    np.save(H/'features.npy',feat)
    print(Counter((r['pool'],r['target']) for r in ledger),flush=True)


if __name__=='__main__':
    cache()

