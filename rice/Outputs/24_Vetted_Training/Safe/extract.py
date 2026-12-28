"""Training inputs only. Use the 26 allowed negative photos and earlier positive proposals."""
from safe_guard import *
from PIL import ImageOps
sys.path.insert(0,str(OUT/'17_Multiscale/Fusion'))
from samples import training
from tiles import candidate
from dev_data import dev

def examples():
    fit=read(ROOT/'Split/train.csv')
    d=OUT/'22_FP_Review'
    assert len(fit)==46 and len(set(r['image_id'] for r in fit))==26
    maps=OUT/'17_Multiscale/Maps'
    ids=json.loads((maps/'A_screen.json').read_text())['ids']
    assert ids==json.loads((maps/'context_screen.json').read_text())['ids']
    aa,cc=[np.load(maps/(k+'_screen.npy'),mmap_mode='r') for k in ('A','context')]
    for uid in sorted(set(r['image_id'] for r in fit)):
        rows=[r for r in fit if r['image_id']==uid]
        j=ids.index(uid)
        assert all(sha(d/r['image'])==r['image_sha256'] and sha(d/r['mask'])==r['mask_sha256'] for r in rows)
        im=ImageOps.exif_transpose(Image.open(d/rows[0]['image'])).convert('RGB')
        a,c=aa[j],cc[j]
        raw=candidate.filtered(a,c,im,128)[0]
        expected=[np.asarray(Image.open(d/r['mask']).convert('L'))>127 for r in rows]
        assert len(proposals(raw))==len(rows) and all(any(np.array_equal(m,t) for t in expected) for m in proposals(raw))
        yield dict(id=uid,group=rows[0]['group_id'],source='approved_fp',role='fit',target=0,**describe(im,a,c,raw))
    folder=OUT/'17_Multiscale'
    roster={r['id']:r for r in read(folder/'Training/logs/roster.csv') if r['kind'] in ('approved','Blast')}
    with np.load(folder/'Fusion/context.npz') as z:
        context=dict(zip(z['ids'],z['c'],strict=True))
    positives={r['id'] for r in read(folder/'Fusion/margin_features.csv') if r['id'] in roster and int(r['base'])}
    found=set()
    def positive(uid,im,a):
        r=roster[uid]
        c=context[uid]
        raw=candidate.filtered(a,c,im,128)[0]
        assert candidate.alert(raw)
        found.add(uid)
        with np.load(folder/'Training/cache'/f"{int(r['index']):03d}.npz") as z:
            assert np.array_equal(z['teacher'],a) and z['target'].any()
        return dict(id=uid,group='pos'+r['fold_group'],source=r['source'],role=r['role'],target=1,**describe(im,a,c,raw))
    for r,im,a,y in training(lambda r,p:r['id'] in positives):
        yield positive(r['id'],im.convert('RGB'),a)
    for r,im,_,c,y in dev():
        if r['id'] in positives:
            assert np.array_equal(c,context[r['id']])
            with np.load(folder/'Training/cache'/f"{int(roster[r['id']]['index']):03d}.npz") as z:
                yield positive(r['id'],im,z['teacher'])
    assert found==positives

if __name__=='__main__':
    rows=list(examples())
    save(HERE/'fit.csv',rows)
    print('photos',len(rows))

