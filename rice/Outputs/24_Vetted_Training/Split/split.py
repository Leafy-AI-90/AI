"""Make immutable photo assignments and the list of accepted negative pixels."""
import csv, hashlib, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

here = Path(__file__).resolve().parent
out = here.parents[1]
review = out/'22_FP_Review'
dec = here.parent/'Decisions'
ref = out/'21_Joint_Challenge/Benchmark'
pairs = {'Healthy0393':'Healthy0269','Healthy0334':'Healthy0079','Healthy0566':'Healthy0479'}

def read(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write(name, rows, cols=None):
    with (here/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols or list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def build():
    if not __debug__: raise RuntimeError('Run without -O')
    controls=read(ref/'controls.csv')
    assert sha(ref/'controls.csv')==json.loads((ref/'control.json').read_bytes())['identities']
    archive=read(ref/'archive_photos.csv')
    external={r['id']:r for r in read(out/'20_Multileaf/Data/manifest.csv') if r['split'].startswith('eval_')}
    assert len(archive)==28 and set(external)=={r['id'] for r in archive}
    rgb={r['id']:r['rgb_sha'] for r in controls}
    rgb.update({i:r['rgb_sha256'] for i,r in external.items()})
    assert len(rgb)==970 and len(controls)==942
    ids={r['id'] for r in controls if r['group']=='screen' and r['label']=='Healthy' and r['flag']=='1'}
    group={i:pairs.get(i,i) for i in ids}
    ranked=sorted(set(group.values()),key=lambda i:hashlib.sha256(('Leafy24:'+i).encode()).digest())
    assert len(ids)==108 and len(ranked)==105
    reserved=set(ranked[:26])
    raw=dec/'Leafy_FP_c8640083b1.json'
    assert sha(raw)=='8d53a9d26a8a13825a5e6f1bc83edbb1b0bd10e3f94cb97790ea2b973e05f6bd'
    reviewed={r['region_id']:r for r in json.loads(raw.read_bytes())['regions']}
    master={r['region_id']:r for r in read(review/'master.csv')}
    rows=read(dec/'regions.csv')
    assert len(rows)==len(master)==194 and set(master)==set(reviewed)=={r['region_id'] for r in rows}
    by=defaultdict(list)
    for r in rows:
        k=r['region_id']
        assert all(r[f]==reviewed[k][f] for f in ('image_id','region_id','image_sha256','mask_sha256','decision','notes','category'))
        assert all(r[f]==master[k][f] for f in ('image_id','region_id','image_sha256','mask_sha256','image','mask','area','trigger','sheet'))
        by[r['image_id']].append(r)
    assert set(by)==ids
    verdict={i:next(iter(v)) if len(v)==1 else 'mixed' for i in ids for v in [{r['decision'] for r in by[i]}]}
    blocked={group[i] for i in ids if verdict[i]!='approve_fp' or any(r['notes'].strip() for r in by[i])}
    fit={i for i in ids if group[i] not in reserved|blocked}
    assert {group[i] for i in fit}.isdisjoint(group[i] for i in ids-fit)
    assert {rgb[i] for i in fit}.isdisjoint(rgb[i] for i in rgb.keys()-fit)
    registered=read(out/'02_Sources/JournalData/dedup_review.csv')
    extra={r['id'] for r in registered if r['canonical_id'] in ids and r['id'] not in ids}
    assert extra=={'Healthy0207','Healthy0245','Healthy0387'} and extra.isdisjoint(rgb)
    assert {r['canonical_id'] for r in registered if r['id'] in ids}==ids
    existing=read(out/'17_Multiscale/Training/logs/roster.csv')
    assert not {r['id'] for r in existing}&ids
    assert not {r['sha'] for r in existing}&{r['image_sha256'] for r in rows}
    for i in sorted(fit):
        p=review/by[i][0]['image']
        assert sha(p)==by[i][0]['image_sha256']
        with Image.open(p) as x:
            assert hashlib.sha256(ImageOps.exif_transpose(x).convert('RGB').tobytes()).hexdigest()==rgb[i]
        union=np.zeros((128,128),bool)
        for r in by[i]:
            assert r['decision']=='approve_fp' and not r['notes'].strip()
            assert sha(review/r['mask'])==r['mask_sha256']
            with Image.open(review/r['mask']) as x:
                m=np.asarray(x)>0
            assert m.shape==union.shape and m.sum()==int(r['area']) and not (union&m).any()
            union|=m
        with Image.open(review/by[i][0]['trigger']) as x:
            assert np.array_equal(np.asarray(x)>0,union)
    full=[]
    for r in controls+archive:
        i=r['id']
        role=r['group']
        if role=='screen':
            if r['label']=='Blast': role='blast'
            elif i not in ids: role='quiet'
            elif group[i] in reserved: role='audit'
            elif i in fit: role='train'
            else: role='excluded'
        full.append(dict(id=i,group=r['group'],label=r['label'],flag=r['flag'],role=role,
                         group_id=group.get(i,r.get('cluster',i)),verdict=verdict.get(i,'')))
    roles=Counter(r['role'] for r in full)
    assert roles==dict(train=26,audit=26,excluded=56,quiet=312,blast=474,benchmark=48,archive=28)
    assert sum(r['role']=='audit' and r['verdict']=='approve_fp' for r in full)==11
    fields='image_id region_id image image_sha256 mask mask_sha256 area category'.split()
    neg=[dict({k:r[k] for k in fields},group_id=group[r['image_id']]) for r in rows if r['image_id'] in fit]
    stats=dict(roles=roles,groups=len(ranked),reserved_groups=len(reserved),reviewed_regions=len(rows),
               train_regions=len(neg),train_pixels=sum(int(r['area']) for r in neg),
               decisions_sha256=sha(raw),controls_sha256=sha(ref/'controls.csv'),
               reviewed_by_role={k:Counter(r['verdict'] for r in full if r['role']==k) for k in ['train','audit','excluded']})
    write('eval.csv',full)
    write('train.csv',neg)
    stats.update(train_sha256=sha(here/'train.csv'),eval_sha256=sha(here/'eval.csv'))
    (here/'split.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')
    print(stats)

if __name__=='__main__': build()
