"""Check source identities of replay positives against all reserved photo groups."""
from split import *
from io import BytesIO
from zipfile import ZipFile

training=here.parent/'Training'

def check():
    if not __debug__: raise RuntimeError('Run without -O')
    old={r['id']:r for r in read(out/'17_Multiscale/Training/logs/roster.csv')}
    fit={i:r for i,r in old.items() if r['role']=='fit' and r['kind'] in ('Blast','approved')}
    assert len(fit)==164
    test=read(here/'eval.csv')
    assert set(fit).isdisjoint(r['id'] for r in test)
    assert {r['fold_group'] for r in fit.values()}.isdisjoint(r['fold_group'] for r in old.values() if r['role']=='dev')
    images={r['id']:r for r in read(out/'04_Models/encoder/training.csv')+read(out/'10_Round2/approved.csv')}
    rgb={r['rgb_sha'] for r in read(ref/'controls.csv')}
    rgb.update(r['rgb_sha256'] for r in read(out/'20_Multileaf/Data/manifest.csv') if r['split'].startswith('eval_'))
    journal={r['id']:r['canonical_id'] for r in read(out/'02_Sources/JournalData/dedup_review.csv')}
    assert {journal[i] for i in fit if i in journal}.isdisjoint(journal[r['id']] for r in test if r['id'] in journal)
    with ZipFile(Path.home()/'Downloads/Rice_handoff.zip') as z:
        checked=[]
        for i,r in fit.items():
            link=images[i]['photo']
            b=(out/link).read_bytes() if r['kind']=='approved' else z.read('Rice_handoff/'+link)
            assert hashlib.sha256(b).hexdigest()==r['sha']
            with Image.open(BytesIO(b)) as im:
                h=hashlib.sha256(ImageOps.exif_transpose(im).convert('RGB').tobytes()).hexdigest()
            assert h not in rgb, i
            checked.append(dict(id=i,kind=r['kind'],source=r['source'],fold_group=r['fold_group'],file_sha256=r['sha'],rgb_sha256=h,components=r['components']))
    write('positive_checks.csv',checked)
    print('Positive replay pool',len(checked),'photos',sum(int(r['components']) for r in checked),'regions, clean against all',len(test),'IDs and registered RGB digests.')
    return fit

if __name__=='__main__': check()
