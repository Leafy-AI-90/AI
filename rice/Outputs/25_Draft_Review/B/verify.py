from pathlib import Path
import csv,json,hashlib
from PIL import Image,ImageDraw,ImageChops
from collections import Counter
B=Path(__file__).resolve().parent
src=B.parents[1]/'24_Vetted_Training'/'Reannotation'
with (src/'regions.csv').open(encoding='utf-8-sig') as f: rows=[r for r in csv.DictReader(f) if 47<=int(r['order'])<=92]
records=json.loads((B/'drafts.json').read_text())
assert len(records)==len(rows)==46
seen={}
counts=Counter()
for row,record in zip(rows,records):
    rid,uid=row['region_id'],row['image_id']
    assert (rid,uid)==(record['region_id'],record['image_id'])
    assert (record['status']=='outlined')==bool(record['polygons'])
    counts[record['status']]+=1
    size=int(row['width']),int(row['height'])
    trig=Image.open(src/row['trigger_mask']).convert('L').resize(size,Image.Resampling.NEAREST)
    assert hashlib.sha256((src/row['trigger_mask']).read_bytes()).hexdigest()==row['mask_sha256']
    assert hashlib.sha256((src/row['original']).read_bytes()).hexdigest()==row['image_sha256']
    if uid not in seen: seen[uid]=Image.new('L',size)
    for p in record['polygons']:
        counts['polygons']+=1
        mask=Image.new('L',size)
        ImageDraw.Draw(mask).polygon([tuple(pt) for pt in p],fill=255)
        assert not ImageChops.darker(mask,seen[uid]).getbbox(),rid
        assert ImageChops.darker(mask,trig).getbbox(),rid
        seen[uid]=ImageChops.lighter(mask,seen[uid])
print(counts,len(seen),'images')
