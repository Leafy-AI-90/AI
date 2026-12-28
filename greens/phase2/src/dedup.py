"""Cross-check new and old sources. Keep the review independent of training."""
from mine import *
import numpy as np,zipfile
sys.path.insert(0,str(Path('../audit').resolve()))
from duplicates import fingerprint,TOLERANCE
from collections import Counter
def features():
    rows=[r for r in csv.DictReader(open(BASE/'downloads.csv',encoding='utf8')) if r['sha']]
    xs=[]
    for r in rows:
        b=Path('photos',r['id']+'.jpg').read_bytes()
        assert hashlib.sha256(b).hexdigest()==r['sha']
        im=ImageOps.exif_transpose(Image.open(io.BytesIO(b))).convert("RGB")
        assert hashlib.sha256(im.tobytes()).hexdigest()==r['rgb']
        xs.append(fingerprint(im))
    n=len(xs)
    bok={r['photo_id']:r for r in csv.DictReader(open('../audit/evidence/photos.csv'))}
    with zipfile.ZipFile('../data/raw/Bok_Choy_Dataset.zip') as z:
        for path in z.namelist():
            key=Path(path).stem
            if key not in bok or not path.endswith('.jpg'):continue
            b=z.read(path)
            im=Image.open(io.BytesIO(b)).convert("RGB")
            a=bok[key]
            assert hashlib.sha256(b).hexdigest()==a['file_sha256']
            rows.append(dict(id=key,sha=a['file_sha256'],rgb=a['rgb_sha256']))
            xs.append(fingerprint(im))
    assert len(rows)==n+len(bok)
    x=np.stack(xs)
    a=x[:n].reshape(n,-1)
    sims=np.stack([a @ np.rot90(arr,k,(1,2)).reshape(len(x),-1).T for arr in [x,x[:,:,::-1]] for k in range(4)])
    win=sims.argmax(0)
    mx=sims.max(0)
    edges=[]
    for i,r in enumerate(rows[:n]):
        for j in range(i+1,len(rows)):
            s=rows[j]
            f=r['sha']==s['sha']
            same=r['rgb']==s['rgb']
            if f or same or mx[i,j]>TOLERANCE:
                edges.append(dict(left=r['id'],right=s['id'],same_file=f,same_pixels=same,r=round(float(mx[i,j]),7),flip_before_rotation=int(win[i,j])>=4,ccw=int(win[i,j]%4)*90))
    if edges:save(BASE/'pairs.csv',edges)
    else:(BASE/'pairs.csv').write_text('left,right,same_file,same_pixels,r,flip_before_rotation,ccw\n')
    prior=list(csv.DictReader(open(BASE/'prior.csv')))
    overlap=[(r['id'],p['id']) for r in rows[:n] for p in prior if r['id']=='I'+p['url'].split('/')[-2] or r['sha']==p['sha256']]
    report=dict(screened=n,archive=len(bok),within_pairs=n*(n-1)//2,archive_pairs=n*len(bok),legacy_matches=len(overlap),exact=sum(e['same_file'] for e in edges),pixels=sum(e['same_pixels'] for e in edges),flagged=len(edges),archive_flags=sum(e['right'] in bok for e in edges),max_archive_r=float(mx[:,n:].max()))
    (BASE/'dedup.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':features()
