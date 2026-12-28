"""Create an offline diagnostic viewer from the verified archival photo and mask review."""
import base64,json,csv
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
archive=here.parents[1]/'15_Boundaries'
where=archive/'Independent/Review/index.html'
s=where.read_text(encoding='utf8')
data=json.loads(s.split('const data=',1)[1].split(',modes=',1)[0])
data={k:v for k,v in data.items() if v['label']=='Blast'}
assert len(data)==30
targets=list(csv.DictReader((here/'targets.csv').open(encoding='utf8')))
expected={}
for row in targets:
 key=row['id'],row['grid'],row['region']
 fields=['why','covered','pieces','best_references','best_iou']
 record=expected.setdefault(key,dict(region=int(row['region']),size=row['size'],area=int(row['area']),peak=float(row['peak_A']),raw=int(row['raw_count']),box=[int(row[k]) for k in ['xmin','ymin','xmax','ymax']]))
 record[row['model']]=[row[k] for k in fields]
ext=here.parent/'Augmentation/Benchmark/AddOnly'
for row in csv.DictReader((ext/'targets.csv').open(encoding='utf-8-sig')):
 if row['model']!='add_only':continue
 k=row['id'],row['grid'],row['region']
 q=expected[k]
 q['add_only']=['hit' if row['matched']=='1' else 'miss',row['covered'],row['touches'],'',row['best_iou']]
for n in (128,512):
 with np.load(ext/'Masks'/f'add_only_{n}.npz') as z:
  extraids=list(z['ids']);extra=z['pred']
 with np.load(archive/'Benchmark/Masks'/f'A_raw_{n}.npz') as z:
  ids=list(z['ids']);raw=z['pred']
 for uid,v in data.items():
  t=v[str(n)]
  t['A_raw']=dict(mask=base64.b64encode(np.packbits(raw[ids.index(uid)].ravel(),bitorder='little').tobytes()).decode())
  t['add_only']=dict(mask=base64.b64encode(np.packbits(extra[extraids.index(uid)].ravel(),bitorder='little').tobytes()).decode())
  del t['suppress'],t['spatial'],t['centers']
  t['regions']=[q for (image,g,i),q in expected.items() if image==uid and g==str(n)]
assert len(expected)==459 and all('add_only' in q for q in expected.values())
for uid,g,i in [('PS80','512','2'),('PS77','512','6'),('PS79','512','5'),('RB13','512','7'),('Blast/BLAST2_031.JPG','512','3')]:
 assert (uid,g,i) in expected
template=(here/'review_template.html').read_text(encoding='utf-8-sig')
(here/'Review.html').write_text(template.replace('__DATA__',json.dumps(data,separators=(',',':'))),encoding='utf8')
print('Review ready for 30 photos, 459 reference regions and four masks per reference.')
