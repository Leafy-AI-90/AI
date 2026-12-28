"""Rebuild this frozen sparse review import with Python 3.10+, Pillow and NumPy."""
import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
ROOT = OUT.parent
VET = OUT / '24_Vetted_Training'
DRAFT = OUT / '25_Draft_Review'
REVIEW = OUT / '27_Editable_Review'
DATASET = '2d93357ee4f13b63f3b0efe41f04e1eab67dc8eb186c29da70752fc3403e1c6a'
SOURCE = '5b72993dc829ba8e1811b8d39d3409029119e9253ab5de6fac8098d5541aa436'
FRAGMENT = '89a841a06297dc8afeb14da42a5dbdfc9ddb87c66cdef4040954ffa5321cefaf'
EXTRA = {'decision', 'notes', 'edited_polygons', 'alert_decisions'}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), 'duplicate key')
    return obj


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def serial(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()


def relative(path):
    return path.resolve().relative_to(ROOT).as_posix()


def to_csv(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def verify_inputs(raw, fragment):
    require(sha(raw) == SOURCE and sha(fragment) == FRAGMENT, 'wrong frozen export or fragment')
    text = fragment.decode('utf-8-sig').replace('\r\n', '\n')
    require(raw.decode('utf-8-sig').replace('\r\n', '\n').startswith(text), 'fragment mismatch')
    # Both project builders have a read-only check mode. Reconstruct the original
    # cases, triggers, hashes, dimensions and edge traces from the prior queues.
    for folder in [DRAFT, REVIEW]:
        subprocess.run([sys.executable, '-B', str(folder / 'build_review.py'), '--check'], check=True)
    base = (REVIEW / 'Review.html').read_text(encoding='utf-8')
    ref = json.loads(base.split('const data=', 1)[1].split(';\n', 1)[0], object_pairs_hook=unique)
    data = json.loads(raw, object_pairs_hook=unique)
    require(set(data) == {'schema', 'dataset', 'cases'} and data['schema'] == 'leafy-outline-review/v2', 'schema')
    require(sha(serial(ref['cases'])) == ref['dataset'] == DATASET == data['dataset'], 'dataset')
    require(len(data['cases']) == len(ref['cases']) == 107, 'case count')
    for c, fixed in zip(data['cases'], ref['cases'], strict=True):
        cid = fixed['id']
        require(set(c) == set(fixed) | EXTRA and all(c[k] == v for k,v in fixed.items()), cid)
        require(sha(serial(fixed['draft'])) == c['draft_sha256'], cid)
        require(c['decision'] in ['accept', 'no_lesion', 'changes', 'unsure'] and isinstance(c['notes'], str), cid)
        votes = c['alert_decisions']
        require(set(votes) == {t['region_id'] for t in fixed['draft'].get('triggers', [])}, cid)
        require(all(v is None for v in votes.values()), 'unexpected trigger vote')
    return data['cases'], len(text)


def cross(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def intersects(a,b,c,d):
    for k in (0,1):
        if max(a[k],b[k]) < min(c[k],d[k]) or max(c[k],d[k]) < min(a[k],b[k]):
            return False
    return cross(a,b,c)*cross(a,b,d) <= 0 and cross(c,d,a)*cross(c,d,b) <= 0


def raster(polys, size, cid):
    require(isinstance(polys,list) and len(polys) <= 256, cid)
    pixels = np.zeros(size[::-1], dtype=bool)
    for p in polys:
        require(isinstance(p,list) and 3 <= len(p) <= 2048, cid)
        for pt in p:
            require(len(pt)==2 and all(type(v) in (float,int) and math.isfinite(v) and
                    0 <= v <= limit and v == round(v,2) for v,limit in zip(pt,size)), cid)
        # Integer predicates at actual coordinate precision avoid roundoff.
        xy = [tuple(round(x*100) for x in pt) for pt in p]
        require(len(set(xy)) == len(xy), cid)
        edges = list(zip(xy, xy[1:] + xy[:1]))
        require(sum(cross((0,0),a,b) for a,b in edges) != 0, cid)
        for i,(a,b) in enumerate(edges):
            t = edges[(i+1) % len(edges)][1]
            require(cross(a,b,t) or sum((a[k]-b[k])*(t[k]-b[k]) for k in (0,1)) < 0, cid)
            for j,(c,d) in enumerate(edges[:i]):
                if i-j not in (1,len(edges)-1):
                    require(not intersects(a,b,c,d), cid)
        plane = Image.new('1', size)
        ImageDraw.Draw(plane).polygon([tuple(pt) for pt in p], fill=1)
        part = np.asarray(plane)
        require(part.any() and not (part & pixels).any(), cid)
        pixels |= part
    return pixels


def alert_mask(path, expected, size):
    require(sha(path.read_bytes()) == expected, path)
    with Image.open(path) as im:
        im = im.convert('L')
        require(im.size == (128,128) and set(np.unique(np.asarray(im))) == {0,255}, path)
        return np.asarray(im.resize(size, Image.Resampling.NEAREST)) > 0


def classify(c):
    decision = c['decision']
    cid = c['id']
    flags = []
    if c['draft']['confidence'] == 'low':
        flags.append('low_confidence_draft')
    if 'tentative' in c['visual_status']:
        flags.append('tentative_draft')
    if c['edited_polygons'] is not None:
        flags.append('edited')
    if decision == 'accept':
        if c['notes'].strip():
            require(cid == 'Healthy0275-R02' and 'Revise' in c['notes'], cid)
            return 'ignore', flags + ['accepted_with_revision_request']
        if c['group'] == 'regions':
            flags.append('positive_on_healthy_source')
        return 'positive', flags
    if decision == 'no_lesion':
        require(c['group']=='regions', cid)
        if c['notes'].strip():
            require(cid == 'Healthy0436-R02' and 'No lesion at outlined position' in c['notes'], cid)
            flags.append('other_mark_in_note')
        return 'negative', flags
    return 'ignore', flags + [decision]


def build(cases, length, dest):
    prior = read(VET / 'Decisions/regions.csv')
    old = {r['region_id']:r for r in prior}
    split = {r['id']:r for r in read(VET / 'Split/eval.csv') if r['group']=='screen'}
    paths = {}
    for folder in ['Reannotation','Blast_Check']:
        base = VET / folder
        for r in read(base/'regions.csv'):
            paths[r['region_id']] = (base / (r.get('trigger_mask') or r['mask'])).resolve()
    by_photo = defaultdict(list)
    for c in cases:
        by_photo[c['draft']['image_id']].append(c)
    photos, rows = [], {}
    overlaps = []
    for uid, items in by_photo.items():
        first = items[0]
        img = (REVIEW / first['original']).resolve()
        require(img.is_relative_to(OUT/'02_Sources'), uid)
        imgsha = sha(img.read_bytes())
        with Image.open(img) as im:
            size = w,h = ImageOps.exif_transpose(im).size
        record = split[uid]
        pos, neg, hold, occupied = [np.zeros((h,w), dtype=bool) for _ in range(4)]
        for c in items:
            cid = c['id']
            require(imgsha == c['image_sha256'] and (REVIEW/c['original']).resolve()==img and
                    size == (c['width'],c['height']), cid)
            trigger = np.zeros_like(pos)
            for t in c['alerts']:
                trigger |= alert_mask(paths[t['region_id']],t['mask_sha256'],size)
            draft = c['draft']['polygons']
            footprint = raster(draft,size,cid)
            if c['edited_polygons'] is not None:
                footprint = raster(c['edited_polygons'],size,cid)
            active = draft if c['edited_polygons'] is None else c['edited_polygons']
            require(not (occupied & footprint).any(), cid)
            occupied |= footprint
            require(c['decision'] != 'accept' or footprint.any(), cid)
            action, flags = classify(c)
            if action == 'positive':
                pos |= footprint
                method = 'accepted_outline'
            elif action == 'negative':
                if footprint.any():
                    neg |= footprint
                    method = 'rejected_outline'
                else:
                    neg |= trigger
                    method = 'no_lesion_trigger'
            else:
                hold |= trigger | footprint
                method = 'ignore'
            rows[cid] = dict(case_id=cid,image_id=uid,decision=c['decision'],action=action,
                flags='|'.join(flags),notes=c['notes'],group=c['group'],source_label=record['label'],
                prior_role=record['role'],group_id=record['group_id'],prior_decision=old.get(cid,{}).get('decision',''),
                draft_status=c['draft']['status'],draft_confidence=c['draft']['confidence'],
                polygons=len(active),tentative=c['visual_status'].count('tentative'),mask_basis=method,
                footprint_pixels=int(footprint.sum()),trigger_pixels=int(trigger.sum()),
                overlap_pixels=int((trigger & footprint).sum()),alert_ids='|'.join(t['region_id'] for t in c['alerts']),
                alert_paths='|'.join(relative(paths[t['region_id']]) for t in c['alerts']),
                draft_sha256=c['draft_sha256'],image_sha256=imgsha)
        for r in prior:
            if r['image_id']==uid and r['decision']=='approve_fp':
                old_neg = alert_mask(OUT/'22_FP_Review'/r['mask'],r['mask_sha256'],size)
                conflict = pos & old_neg
                if conflict.any():
                    overlaps.append(dict(region_id=r['region_id'],pixels=int(conflict.sum())))
                    hold |= conflict
        require(not (pos & neg).any(), uid)
        require(not ((pos | neg) & hold).any(), f'overlap with unresolved area on {uid}')
        mask = np.full((h,w),255,dtype=np.uint8)
        mask[pos],mask[neg] = 1,0
        path = HERE / 'Masks' / (uid+'.png')
        out = io.BytesIO()
        Image.fromarray(mask).save(out,format='PNG')
        dest[path] = out.getvalue()
        p,n = int(pos.sum()),int(neg.sum())
        photos.append(dict(image_id=uid,image_path=relative(img),mask_path=relative(path),
            width=w,height=h,positive_pixels=p,negative_pixels=n,unknown_pixels=w*h-p-n,
            image_sha256=imgsha,mask_sha256=sha(dest[path]),source_label=record['label'],
            prior_role=record['role'],group_id=record['group_id'],prior_verdict=record['verdict'],
            unresolved_cases=sum(rows[c['id']]['action']=='ignore' for c in items)))
    require(len(photos)==len({r['image_sha256'] for r in photos})==85, 'photo identity')
    ordered = [rows[c['id']] for c in cases]
    dest[HERE/'cases.csv'] = to_csv(ordered)
    dest[HERE/'photos.csv'] = to_csv(photos)
    stats = dict(dataset_sha256=DATASET,source_sha256=SOURCE,fragment_sha256=FRAGMENT,
        normalized_prefix_chars=length,fragment_is_complete=False,
        cases=len(rows),decisions=Counter(r['decision'] for r in ordered),
        effective=Counter(r['action'] for r in ordered),mask_basis=Counter(r['mask_basis'] for r in ordered),
        positive_polygons=sum(r['polygons'] for r in ordered if r['action']=='positive'),
        positive_healthy_photos=sum(r['source_label']=='Healthy' and r['positive_pixels']>0 for r in photos),
        prior_to_current=Counter(r['prior_decision']+' to '+r['decision'] for r in ordered if r['prior_decision']),
        prior_negative_conflicts=overlaps,alerts=sum(len(c['alerts']) for c in cases),
        explicit_blast_alert_votes=0,photos=len(photos),
        photo_composition=Counter(('positive' if r['positive_pixels'] else '')+
            ('+negative' if r['negative_pixels'] else '') or 'ignore' for r in photos),
        pixels={k:sum(r[k+'_pixels'] for r in photos) for k in ['positive','negative','unknown']})
    dest[HERE/'validation.json'] = (json.dumps(stats,indent=2)+'\n').encode()
    print(dest[HERE/'validation.json'].decode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=HERE/'Source/review.json')
    parser.add_argument('--fragment',type=Path,default=HERE/'Source/fragment.txt')
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    raw,frag = args.source.read_bytes(),args.fragment.read_bytes()
    cases,length = verify_inputs(raw,frag)
    dest = {HERE/'Source/review.json':raw,HERE/'Source/fragment.txt':frag}
    build(cases,length,dest)
    for path,data in dest.items():
        if args.check or path.exists():
            require(path.read_bytes()==data, f'missing or changed {path}')
    for path,data in dest.items():
        if not args.check and not path.exists():
            path.parent.mkdir(exist_ok=True)
            with path.open('xb') as f:
                f.write(data)
        require(path.read_bytes()==data,path)


if __name__ == '__main__':
    main()

