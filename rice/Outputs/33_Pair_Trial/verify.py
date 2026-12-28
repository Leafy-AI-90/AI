"""Read-only independent artifact checks after both screen runs."""
import os
for var in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='2'
import csv,hashlib,json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

H=Path(__file__).resolve().parent
O=H.parent
W=H/'Spatial'
I=O/'30_Review_Import'
D=O/'24_Vetted_Training'
if not __debug__: raise ValueError('Run without optimization')


def table(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def check_sha(path,expected):
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==expected,path


def png(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('L'))


def verify_reviews():
    document=json.loads((I/'Source/review.json').read_bytes())
    by_id={r['case_id']:r for r in table(I/'cases.csv')}
    photos={r['image_id']:r for r in table(I/'photos.csv')}
    assert len(document['cases'])==len(by_id)==107 and len(photos)==85
    assert len(set(r['image_sha256'] for r in photos.values()))==85
    groups=defaultdict(list)
    for c in document['cases']:
        uid=c['draft']['image_id']
        assert c['id'] in by_id and c['decision']==by_id[c['id']]['decision']
        groups[uid].append(c)
    assert groups.keys()==photos.keys()
    tally=Counter()
    for uid,cases in groups.items():
        r=photos[uid]
        check_sha(O.parent/r['image_path'],r['image_sha256'])
        check_sha(O.parent/r['mask_path'],r['mask_sha256'])
        arr=png(O.parent/r['mask_path'])
        assert arr.shape==(int(r['height']),int(r['width']))
        expected=np.full_like(arr,255)
        for c in cases:
            if c['decision'] not in ('accept','no_lesion') or c['id']=='Healthy0275-R02': continue
            value=int(c['decision']=='accept')
            assert c['edited_polygons'] is None
            polys=c['draft']['polygons']
            plane=Image.new('L',arr.shape[::-1])
            if polys:
                for p in polys:
                    ImageDraw.Draw(plane).polygon([tuple(v) for v in p],fill=255)
            else:
                assert value==0
                with Image.open(O.parent/by_id[c['id']]['alert_paths']) as im:
                    plane=im.convert('L').resize(plane.size,Image.Resampling.NEAREST)
            expected[np.asarray(plane)>0]=value
        assert np.array_equal(expected,arr),uid
        for val,key in [(1,'positive_pixels'),(0,'negative_pixels'),(255,'unknown_pixels')]:
            n=int((arr==val).sum())
            assert n==int(r[key])
            tally[key]+=n
    assert tally==dict(positive_pixels=119614,negative_pixels=85059,unknown_pixels=236096797)
    print('Sparse masks',tally,flush=True)


def split_check():
    roles={r['id']:r for r in table(D/'Split/eval.csv') if r['group']=='screen'}
    freq=Counter(r['group_id'] for r in roles.values())
    banned={uid for uid,r in roles.items() if r['role']=='audit' or freq[r['group_id']]>1 or r['label']=='Blast'}
    for path in [H/'training.csv',W/'pixels.csv']:
        rows=table(path)
        assert not {r['id'] for r in rows}&banned
        assert len({(r['group'],r['fold']) for r in rows})==len({r['group'] for r in rows})
    assert len(table(H/'pairs.csv'))==58*5
    lookup={r['region_id']:r for r in table(H/'training.csv')}
    for r in table(H/'pairs.csv'):
        a,b=lookup[r['negative']],lookup[r['positive']]
        assert a['target']=='0' and b['target']=='1' and a['group']!=b['group']
    return roles


def check_scores(roles):
    for folder in [H,W]:
        for name,key in [('locked.json','inputs'),('scored.json' if folder==H else 'summary.json','sha256')]:
            for p,h in json.loads((folder/name).read_text())[key].items():
                check_sha(O/p,h)
    selected=[r for r in table(H/'validation.csv') if r['selected']=='1']
    assert len(selected)==9
    for arm in ['original','updated','paired','spatial']:
        spatial=arm=='spatial'
        folder=W if spatial else H
        photos=[r for r in table(folder/'photos.csv') if r.get('arm',arm)==arm]
        regions=[r for r in table(folder/'regions.csv') if r.get('arm',arm)==arm]
        assert len(photos)==894 and len(regions)==1604
        assert len({r['id'] for r in photos})==894
        assert len({r['region_id'] for r in regions})==1604
        retained=set(); veto=set()
        cut=json.loads((W/'locked.json').read_text())['region_cutoff']
        for r in regions:
            if spatial: keep=float(r['score'])>=cut
            else:
                keep=any(float(r['score_'+v['seed']])>=float(v['threshold']) for v in selected if v['arm']==arm)
            if keep: retained.add(r['id'])
        for r in photos:
            uid=r['id']
            assert r['joint_veto']==roles[uid]['flag'] and r['label']==roles[uid]['label']
            assert int(r['prediction'])==int(uid in retained)<=int(r['joint_veto'])
            assert int(r['veto'])==int(r['joint_veto'])-int(r['prediction'])
            if r['veto']=='1': veto.add(uid)
        if spatial:
            result=json.loads((W/'summary.json').read_text())
        else:
            result,=[r for r in table(H/'screen.csv') if r['arm']==arm and r['selected']=='1' and r['seed']=='all']
            assert result['veto_ids']=='|'.join(sorted(veto))
        for label in ('Healthy','Blast'):
            assert int(result[label.lower()+'_alerts'])==sum(roles[i]['label']==label for i in retained)
        print(arm,'recomputed vetoes',len(veto),flush=True)


def overlap():
    rows=table(W/'overlap.csv')
    assert len(rows)==123
    for r in rows:
        p=W/'Refined'/(r['id']+'.png')
        check_sha(p,r['mask_sha256'])
        kept=png(p)>0
        assert int(kept.sum())==sum(int(r['retained_'+k]) for k in ['positive','negative','unknown'])
        target=I/'Masks'/p.name
        if target.is_file():
            mask=png(target)
            assert int((kept&(mask==1)).sum())==int(r['retained_positive'])
            assert int((kept&(mask==0)).sum())==int(r['retained_negative'])
        else:
            assert int(r['retained_negative'])==int(kept.sum())
    for entry in table(W/'overlap_summary.csv'):
        q=[r for r in rows if r['role']==entry['role']]
        assert len(q)==int(entry['photos'])
        for key in list(rows[0])[3:-1]:
            assert sum(int(r[key]) for r in q)==int(entry[key])
    print('Refined masks verified',len(rows),flush=True)


if __name__=='__main__':
    verify_reviews()
    check_scores(split_check())
    overlap()

