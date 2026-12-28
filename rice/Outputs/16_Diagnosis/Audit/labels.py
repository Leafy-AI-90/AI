"""Audit source-level and model-grid annotations. No held-out test member is opened."""
from pathlib import Path
import csv,io,zipfile
import numpy as np
from PIL import Image
from scipy.ndimage import label
from collections import Counter
HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]
def read(p):
    with open(OUT/p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,data):
    with (HERE/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def components(y):
    ids,n=label(y,np.ones((3,3)))
    return ids,np.bincount(ids.ravel(),minlength=n+1)[1:]
def resized(y,n):
    return np.asarray(y.resize((n,n),Image.Resampling.NEAREST))>127
def check():
    arc=zipfile.ZipFile(Path.home()/'Downloads/Rice_handoff.zip')
    train=read('09_Reviewed/Training/res512/training.csv')
    index={r['id']:r for r in train}
    own=read('09_Reviewed/approved.csv')
    more=read('10_Round2/approved.csv')
    assert len(set(r['id'] for r in own))==76
    assert [r['id'] for r in train]==[r['id'] for r in read('04_Models/encoder/training.csv')+own]
    later={r['id']:r for r in more}
    meta=read('04_Models/encoder/training.csv')+[r for r in read('../RicePilot/Training/split.csv') if r['role'] in ('primary','challenge','external','dev')]
    results=[]
    for r in meta+own:
        k=r['id']
        role=r.get('role','approved')
        if role=='approved':
            im=Image.open(OUT/r['photo'])
            mask=Image.open(OUT/r['mask']).convert('L')
        else:
            im=Image.open(io.BytesIO(arc.read('Rice_handoff/'+r['photo'])))
            mask=Image.open(io.BytesIO(arc.read('Rice_handoff/'+r['mask']))).convert('L')
        assert im.size==mask.size
        full=np.asarray(mask)>127
        ids,sizes=components(full)
        row=dict(id=k,role=role,kind=r.get('label','approved'),source=r['source'],width=im.width,height=im.height,
                 stretch=max(im.size)/min(im.size),exif=im.getexif().get(274,1),original_regions=len(sizes),original_share=full.mean())
        for n in (512,128):
            grid=resized(mask,n)
            scaled_ids=np.asarray(Image.fromarray(ids).resize((n,n),Image.Resampling.NEAREST))
            assert np.array_equal(scaled_ids>0,grid)
            parts,a=components(grid)
            if n==512 and k in index:assert int(index[k]['mark_pixels'])==int(grid.sum())
            ratio=(n//128)**2
            count=np.unique(np.column_stack((scaled_ids[grid],parts[grid])),axis=0)
            missing=len(sizes)-len(np.unique(count[:,0]))
            merges=int(np.sum(np.bincount(count[:,1])>=2))
            splits=int(np.sum(np.bincount(count[:,0])>=2))
            values=dict(regions=len(a),pixels=int(grid.sum()),small=int((a<32*ratio).sum()),small_pixels=int(a[a<32*ratio].sum()),
                 tiny=int((a<=4*ratio).sum()),tiny_pixels=int(a[a<=4*ratio].sum()),below_alert_area=int((a<8*ratio).sum()),
                 largest=int(a.max(initial=0)),missing=missing,splits=splits,merges=merges)
            row.update({f'{key}_{n}':val for key,val in values.items()})
        row.update(clear_512=int(index[k]['clear_pixels']) if k in index else 0,unchanged_in_round2=int(k in later and later[k]['mask_sha256']==r.get('mask_sha256')))
        results.append(row)
    save('labels.csv',results)
    groups={'dense A':[r for r in results if r['role']=='fit' and r['kind']=='Blast'],
            'partial A':[r for r in results if r['role']=='approved'],
            'dev':[r for r in results if r['role']=='dev' and r['kind']=='Blast'],
            'evaluation':[r for r in results if r['role'] in ('primary','external','challenge') and r['kind']=='Blast']}
    for name,g in groups.items():
        print(name,len(g),Counter(r['source'] for r in g),'exif',Counter(r['exif'] for r in g))
        print('original regions',sum(r['original_regions'] for r in g),'stretch>=3',sum(r['stretch']>=3 for r in g),
              'short<512',sum(min(r['height'],r['width'])<512 for r in g),'clear',sum(r['clear_512'] for r in g),
              'unchanged',sum(r['unchanged_in_round2'] for r in g))
        for n in ('512','128'):
            print(n,{k:sum(r[k] for r in g) for k in g[0] if k.endswith('_'+n)})
    for r in sorted(groups['evaluation'],key=lambda r:-r['stretch'])[:3]:print(r)
if __name__=='__main__':check()

