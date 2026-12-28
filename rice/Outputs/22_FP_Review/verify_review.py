"""Offline validation of both observation ledgers, review app, original images and masks."""
from pathlib import Path
import csv,hashlib,json,re
from collections import Counter
from functools import lru_cache
from PIL import Image,ImageOps
import numpy as np
root=Path(__file__).resolve().parent
def read(path):
 with (root/path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
@lru_cache(None)
def filehash(path):
 return hashlib.sha256((root/path).read_bytes()).hexdigest()
def ledger(folder,pattern,n):
 paths=sorted((root/folder).glob(pattern))
 assert len(paths)==n
 entries=[r for p in paths for r in read(p)]
 assert len(entries)==len({r['region_id'] for r in entries})==194
 return {r['region_id']:r for r in entries}
primary=ledger('Batches','[0-9][0-9].csv',9)
other=ledger('QA','second*.csv',3)
source=read('Core/regions.csv');master=read('master.csv');photos=read('photos.csv')
html=(root/'Review.html').read_text(encoding='utf-8')
data=json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>',html,re.DOTALL)[1])
assert len(source)==len(master)==len(data['rows'])==194 and len(photos)==108
assert set(primary)==set(other)=={r['region_id'] for r in master}
priority=['routine','uncertain','label_check']
def highest(flags):return max(flags,key=priority.index)
masks={};counts=Counter()
for r,u,e in zip(source,master,data['rows'],strict=True):
 rid=r['region_id'];uid=r['image_id']
 assert u['region_id']==e['region_id']==rid and u['image_id']==e['image_id']==uid
 x,y=primary[rid],other[rid]
 for key in ['category','confidence','observation','flag']:
  assert x[key]==u[key]==e[key] and y[key]==u['second_'+key]==e['second_'+key]
 assert type(e['disagreement']) is int and e['disagreement']==int(u['disagreement'])==int(x['category']!=y['category'])
 assert highest([x['flag'],y['flag']])==u['priority']==e['priority']
 assert 'decision' not in e and 'decision' not in u
 for key in ['image','sheet','trigger']:
  assert (root/u[key]).resolve()==(root/'Core'/r[key]).resolve()
  assert (root/u[key]).is_file()
 for key in ['image','sheet']:assert u[key]==e[key]
 assert u['mask']=='Core/Regions/'+rid+'.png'
 assert filehash(u['image'])==u['image_sha256']==e['image_sha256']
 assert filehash(u['mask'])==u['mask_sha256']==e['mask_sha256']
 with Image.open(root/u['sheet']) as img:img.verify()
 with Image.open(root/u['mask']) as img:mask=np.array(img)>0
 assert mask.shape==(128,128) and int(mask.sum())==int(r['area'])==e['area']
 grid=np.zeros_like(mask)
 for x,y in re.findall(r'M(\d+) (\d+)h1v1h-1z',e['hit']):grid[int(y),int(x)]=True
 assert np.array_equal(grid,mask)
 if uid not in masks:
  masks[uid]=np.zeros_like(mask)
  with Image.open(root/u['image']) as img:assert ImageOps.exif_transpose(img).size==(e['width'],e['height'])
 assert not (masks[uid]&mask).any()
 masks[uid]|=mask
 counts[u['priority']]+=1
assert set(masks)=={p['image_id'] for p in photos}
for p in photos:
 uid=p['image_id'];part=[r for r in master if r['image_id']==uid]
 assert int(p['regions'])==len(part) and int(p['disagreements'])==sum(int(r['disagreement']) for r in part)
 assert p['priority']==highest(r['priority'] for r in part)
 assert p['primary_region']==max(part,key=lambda r:int(r['area']))['region_id']
 assert p['image']==part[0]['image'] and p['image_sha256']==part[0]['image_sha256']
 with Image.open(root/part[0]['trigger']) as f:assert np.array_equal(masks[uid],np.asarray(f)>0)
assert data['hash']==hashlib.sha256(json.dumps([(r['region_id'],r['image_sha256'],r['mask_sha256']) for r in master]).encode()).hexdigest()
print('Verified',len(master),'observations per pass,',len(photos),'photos')
print('Disagreements',sum(int(r['disagreement']) for r in master),'regions',sum(int(p['disagreements'])>0 for p in photos),'photos')
print('Region priorities',counts,'Photo priorities',Counter(r['priority'] for r in photos))
print('Ledger identity',data['hash'])
for f in ['Review.html','master.csv','photos.csv']:print(f,filehash(f))

