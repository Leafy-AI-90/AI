"""Build the offline review page from the two queues. Requires Pillow."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / '24_Vetted_Training'
REG = PRIOR / 'Reannotation'
BLAST = PRIOR / 'Blast_Check'


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def serial(obj):
    return json.dumps(obj, separators=(',', ':'), sort_keys=True, allow_nan=False)


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def alert(directory, row):
    path = directory / (row.get('mask') or row['trigger_mask'])
    sha = digest(path.read_bytes())
    check(sha == row.get('mask_sha256', sha), path)
    with Image.open(path) as image:
        check(image.size == (128, 128), path)
        pixels = {(x, y) for x in range(128) for y in range(128) if image.getpixel((x, y))}
    check(pixels and len(pixels) == int(row.get('area_128', len(pixels))), path)
    edges = []
    for x, y in sorted(pixels):
        for dx, dy, a, b, c, d in [
            (-1, 0, x, y, x, y+1), (1, 0, x+1, y, x+1, y+1),
            (0, -1, x, y, x+1, y), (0, 1, x, y+1, x+1, y+1)
        ]:
            if (x+dx, y+dy) not in pixels:
                edges.append([a, b, c, d])
    return dict(region_id=row['region_id'], edge=edges, mask_sha256=sha)


def build():
    rows = read(REG / 'regions.csv')
    photos = read(BLAST / 'photos.csv')
    triggers = read(BLAST / 'regions.csv')
    marks = read(ROOT / 'Blast/polygons.csv')
    check([len(rows), len(photos), len(triggers)] == [92, 15, 19], 'Queue counts')
    drafts = []
    for folder in ('A', 'B', 'Blast'):
        drafts.extend(json.loads((ROOT / folder / 'drafts.json').read_text(encoding='utf-8-sig')))
    by_id = {d.get('region_id', d['image_id']): d for d in drafts}
    check(len(drafts) == len(by_id) == 107, 'Draft ID count')
    cases = []
    for group, directory, queue, key in [
        ('regions', REG, rows, 'order'), ('blast', BLAST, photos, 'rank')
    ]:
        for order, row in enumerate(sorted(queue, key=lambda r: int(r[key])), 1):
            uid = row['image_id']
            rid = row.get('region_id', uid)
            draft = by_id.pop(rid)
            check(draft['image_id'] == uid and int(row[key]) == order, rid)
            path = (directory / row['original']).resolve()
            check(path.is_relative_to(ROOT.parent) and digest(path.read_bytes()) == row['image_sha256'], path)
            w, h = int(row['width']), int(row['height'])
            with Image.open(path) as image:
                dims = image.size[::-1] if image.getexif().get(274) in (5, 6, 7, 8) else image.size
                check(dims == (w, h), path)
            polys = draft['polygons']
            check(draft['status'] in ('outlined', 'no_lesion', 'unsure')
                  and bool(polys) == (draft['status'] == 'outlined'), rid)
            for poly in polys:
                check(len(poly) >= 3 and all(0 <= x <= w and 0 <= y <= h for x, y in poly), rid)
            visuals = []
            if group == 'blast':
                alerts = [alert(directory, r) for r in triggers if r['image_id'] == uid]
                check([r['region_id'] for r in alerts] == [r['region_id'] for r in draft['triggers']], uid)
                meta = [p for p in marks if p['image_id'] == uid]
                check(len(meta) == len(polys), uid)
                for index, m in enumerate(meta):
                    check(m['polygon_id'] == f'P{index+1:02}' and json.loads(m['points']) == polys[index], uid)
                    visuals.append(m['visual_status'])
            else:
                alerts = [alert(directory, row)]
            cases.append(dict(id=rid, group=group, order=order, width=w, height=h,
                              original=Path(os.path.relpath(path, ROOT)).as_posix(),
                              image_sha256=row['image_sha256'], alerts=alerts, draft=draft,
                              draft_sha256=digest(serial(draft).encode()), visual_status=visuals))
    check(not by_id and sum(len(c['alerts']) for c in cases) == 111, 'Unmatched IDs')
    dataset = digest(serial(cases).encode())
    template = (ROOT / 'review.template.html').read_text(encoding='utf-8-sig')
    check(template.count('__DATA__') == 1, 'Template placeholder')
    payload = serial(dict(dataset=dataset, cases=cases)).replace('<', r'\u003c')
    return template.replace('__DATA__', payload).encode(), dataset


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify generated HTML without writing')
    args = parser.parse_args()
    page, dataset = build()
    target = ROOT / 'Review.html'
    if args.check:
        check(target.read_bytes() == page, 'Stale review page')
    else:
        target.write_bytes(page)
    print('Verified 107 cases, 111 old alerts. Dataset SHA-256', dataset)
