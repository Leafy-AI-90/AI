import csv,itertools
from pathlib import Path
from PIL import Image
import numpy as np
from scipy.ndimage import label,find_objects
core=Path(__file__).resolve().parent
def rows(p):
 with (core/p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
regions=rows('regions.csv')
assert [q['region_id'] for q in regions if int(q['ordinal'])<=12]==[v['region_id'] for v in rows('../Batches/01.csv')]
folder=core/'Regions';folder.mkdir(exist_ok=True)
count=0
for uid,rs in itertools.groupby(regions,lambda r:r['image_id']):
 group=list(rs)
 p=np.asarray(Image.open(core/group[0]['trigger']))>0
 lab,n=label(p,structure=np.ones((3,3)))
 sizes=np.bincount(lab.ravel())
 ordered=sorted(enumerate(find_objects(lab),1),key=lambda r:(-int(sizes[r[0]]),r[1][0].start,r[1][1].start,r[0]))
 assert len(group)==n and p.shape==(128,128)
 union=np.zeros_like(p)
 for r,(k,(y,x)) in zip(group,ordered):
  assert int(r['area'])==int(sizes[k])>=8 and all((core/r[key]).is_file() for key in ('image','trigger','sheet'))
  assert [int(r[v]) for v in ('grid_x0','grid_y0','grid_x1','grid_y1')]==[x.start,y.start,x.stop,y.stop]
  path=folder/(r['region_id']+'.png')
  Image.fromarray((lab==k).astype('uint8')*255).save(path)
  union|=np.asarray(Image.open(path))>0
  count+=1
 assert np.array_equal(union,p)
assert count==194
print(count,'regions verified with exact mask reconstruction')
