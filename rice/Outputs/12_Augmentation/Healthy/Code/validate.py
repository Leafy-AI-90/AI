from check import *
from scipy.sparse.csgraph import connected_components
from datetime import datetime
from time import sleep
p=Path('ORYSA_healthy.zip');d=Path('orysa_dir.bin')
data=json.loads(Path('zenodo.json').read_text())
assert data['doi']=='10.5281/zenodo.17175416' and data['metadata']['license']['id']=='cc-by-4.0'
f=next(x for x in data['files'] if x['key']=='ORYSA_healthy leaves.zip')
def images():
 path=Path('Makeni');path.mkdir(exist_ok=True)
 z=ZipFile(d);offset=f['size']-d.stat().st_size
 z.fp=p.open('rb')
 files=[i for i in z.infolist() if not i.is_dir()]
 assert len(files)==89
 rows=[];seen=set()
 for k,m in enumerate(files):
  m.header_offset+=offset;m._end_offset+=offset
  assert re.fullmatch('ORYSA_healthy leaves/ORYSAa?_[0-9]+[.]jpg',m.filename)
  while m._end_offset>p.stat().st_size:sleep(3)
  b=z.read(m)
  dest=path/Path(m.filename).name
  if not dest.exists():dest.write_bytes(b)
  assert sha(dest.read_bytes())==sha(b)
  im=Image.open(io.BytesIO(b));x=im.getexif();ex=x.get_ifd(0x8769)
  t=ex.get(36867) or x.get(306)
  r=dict(id=dest.stem,photo=(root/dest).relative_to(out).as_posix(),sha256=sha(b),source='Makeni',width=im.width,height=im.height,camera=x.get(272),orientation=x.get(274),captured=t,crc=f'{m.CRC:08x}',repeat=int(sha(b) in seen))
  seen.add(sha(b));rows.append(r)
  if len(rows)%24==0 or len(rows)==len(files):
   n=(len(rows)-1)//24+1
   grid(rows[(n-1)*24:],'source'+str(n),208,6,4)
   write('zenodo_archive.csv',rows)
   print('CRC verified',len(rows),'of 89',len(seen),'distinct',flush=True)
 assert p.stat().st_size==f['size']
 with p.open('rb') as h:assert 'md5:'+hashlib.file_digest(h,'md5').hexdigest()==f['checksum']
 print('Source MD5 verified',flush=True)
 assert len({r['id'] for r in rows})==len(rows)
 return rows
def verify(rows):
 assert sha(Path('train.csv').read_bytes())=='74edf5455d8b28703dfc3171f6c64f376ae95a20218912d99d2caee5ed64a064'
 records=[r for r in rows if not int(r['repeat'])]
 h,n,v=ref();train=read('cluster.csv')
 h.update(r['sha256'] for r in train);n=list(n)+[r['id'] for r in train]
 v=np.vstack([v,desc(np.stack([thumb((out/r['photo']).read_bytes())for r in train]))])
 x=np.stack([thumb((out/r['photo']).read_bytes())for r in records]);u=desc(x)
 a=np.zeros((len(x),len(x)),np.float32);b=np.zeros((len(x),len(v)),np.float32)
 for m in [x,x[:,:,::-1]]:
  for k in range(4):
   y=desc(np.rot90(m,k,axes=(1,2)))
   np.maximum(a,y@u.T,out=a);np.maximum(b,y@v.T,out=b)
 np.fill_diagonal(a,-1);burst=np.zeros_like(a,dtype=bool)
 for i,r in enumerate(records):
  for t,q in enumerate(records):
   if all((r['camera'],r['captured'],q['captured'])) and r['camera']==q['camera']:
    times=[datetime.strptime(z['captured'],'%Y:%m:%d %H:%M:%S') for z in (r,q)]
    burst[i,t]=abs((times[0]-times[1]).total_seconds())<=15
 ng,ix=connected_components((a>=.90)|burst)
 pure=set()
 for i,r in enumerate(records):
  match=r['sha256'] in h or b[i].max()>=.9
  r.update(ref_nearest=n[b[i].argmax()],ref_corr=round(float(b[i].max()),5),prior_match=int(match),near_id=records[a[i].argmax()]['id'],near_corr=round(float(a[i].max()),5),group=int(ix[i])+1)
  if match:pure.add(r['group'])
 selected=[]
 for k in sorted(set(ix)):
  group=sorted([r for r in records if r['group']==k+1],key=lambda r:r['sha256'])
  for t,r in enumerate(group):
   r['chosen']=int(t==0 and k+1 not in pure)
   r['group_count']=len(group)
   if r['chosen']:selected.append(r)
 print('groups',ng,'eligible',len(selected),'max prior',float(b.max()),'max intra',float(a.max()),flush=True)
 print('camera',collections.Counter(r['camera'] for r in records),'timestamps',collections.Counter(str(r['captured'])[:10]for r in records),flush=True)
 print('bursts',int(np.triu(burst,1).sum()),'similar pairs',int(np.triu(a>=.9,1).sum()),flush=True)
 write('validation_all_unique.csv',sorted(records,key=lambda r:r['group']))
 write('validation_candidate.csv',[{k:r[k] for k in ['id','photo','sha256','source']}for r in selected])
 grid(selected,'validation',183,7,6)
if __name__=='__main__':verify(images())
