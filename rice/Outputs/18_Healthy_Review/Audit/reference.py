"""Build prior indexes from existing project records. Do not open sealed test images."""
from pathlib import Path
from collections import defaultdict, Counter
import hashlib,zipfile,io,csv,json,sys
import numpy as np
from PIL import Image,ImageOps
here=Path(__file__).resolve().parent
root=here.parent
out=root.parent
old=out/'12_Augmentation/Healthy'
extra=out/'14_Encoder/Healthy'
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows,fields=None):
 with p.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def thumb(p):
 with Image.open(p) as im:
  im.draft('RGB',(64,64))
  g=ImageOps.exif_transpose(im).convert('L').resize((24,24),Image.Resampling.BILINEAR)
  v=np.array(g,dtype=np.float32).flatten();v-=v.mean()
  return v/max(1.,np.linalg.norm(v))
def ledger():
 prior=np.load(old/'ref.npz',allow_pickle=False)
 checks=defaultdict(set);rows=[]
 def add(tag,seq):
  ids=set(seq);assert all(len(k)==64 for k in ids)
  checks[tag].update(ids)
 add('historical_index',prior['sha'].tolist())
 roster=read(out/'17_Multiscale/Training/logs/roster.csv')
 for role in ['fit','dev']:add('round17_'+role,(r['sha'] for r in roster if r['role']==role))
 add('round15_train',(r['sha'] for r in read(out/'15_Boundaries/Training/logs/train.csv')))
 split=read(out.parent/'RicePilot/Training/split.csv')
 for role in ['fit','dev','hold','primary','external','challenge']:add('split_'+role,(r['sha'] for r in split if r['role']==role))
 images={r['id']:r['sha256'] for r in read(out/'02_Sources/JournalData/images.csv')}
 screen=read(out/'05_Benchmark/photo_screen_split.csv')
 for role in ['screen','similarity_hold']:add(role,(images[r['id']] for r in screen if r['status']==role))
 with zipfile.ZipFile(Path.home()/'Downloads/Rice_handoff.zip') as z:
  meta=list(csv.DictReader(io.StringIO(z.read('Rice_handoff/external/masks.csv').decode('utf-8-sig'))))
  add('sealed_test_metadata',(r['image_sha256'] for r in meta if r['split']=='test'))
 add('external_entire_pool',(r['sha256'] for r in read(old/'validation_all_unique.csv')))
 add('external_representatives',(r['sha256'] for r in read(old/'validation.csv')))
 for name,n in [('historical_index',10555),('sealed_test_metadata',22),('round17_fit',439),('round17_dev',68),('round15_train',477),('screen',894),('similarity_hold',352),('split_hold',10),('external_entire_pool',86),('external_representatives',23)]:
  assert len(checks[name])==n,name
 active=set.union(*checks.values())
 # All 129 AACS rows are selected, held, or in matching groups.
 aacs=read(extra/'extra_decisions.csv')
 assert len(aacs)==129
 add('field_held_or_used_groups',[r['sha256'] for r in aacs])
 first=read(old/'cluster.csv');assert len(first)==834
 pre={r['id'] for r in read(old/'reviewed.csv') if r['reason'] and r['reason']!='unused'}
 pre.update(r['id'] for r in read(extra/'decisions.csv'))
 protected={r['group'] for r in first if not int(r['eligible']) or r['id'] in pre or r['sha256'] in active}
 blocked=[r for r in first if r['group'] in protected]
 add('RiceLeafBD_prior_or_held_groups',[r['sha256'] for r in blocked])
 # Save disjoint prior eligibility and descriptor evidence, not source images.
 for name,ids in checks.items():rows.append(dict(pool=name,hashes=len(ids)))
 write(here/'pools.csv',rows)
 all_hashes=defaultdict(list)
 for name,ids in checks.items():
  for h in ids:all_hashes[h].append(name)
 write(here/'protected.csv',[dict(sha256=k,pools=' '.join(all_hashes[k])) for k in sorted(all_hashes)])
 names=prior['name'].tolist();vectors=[prior['vec']]
 other=[];seen=set()
 for row in blocked+aacs+read(old/'validation_all_unique.csv'):
  h=row['sha256']
  if h in seen:continue
  path=out/row['photo'];assert sha(path)==h
  seen.add(h);names.append(row['id']);other.append(thumb(path))
 vectors.append(np.stack(other))
 assert len(names)==len(set(names))
 np.savez(here/'protected.npz',names=names,vec=np.concatenate(vectors))
 eligible=[r for r in first if r['group'] not in protected]
 write(here/'archive_index.csv',[dict(id=r['id'],sha256=r['sha256'],group=r['group'],stamp=r['stamp']) for r in eligible])
 print('Protected exact',len(all_hashes),'visual',len(names),'prior RiceLeafBD outside held/used groups',len(eligible))
if __name__=='__main__':ledger()
