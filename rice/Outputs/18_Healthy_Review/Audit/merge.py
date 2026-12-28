"""Build a human-review inventory of unmodified source files. No model or class acceptance."""
from reference import *
from scipy.sparse.csgraph import connected_components
from scipy.fft import dctn
from urllib.parse import urlparse
from datetime import datetime
import upstream
import re,os
sources=('Archives','Journals','Field')
keys='id path source source_url license label notes sha256 width height orientation'.split()
def similarities(x,y):
 # Centered grayscale correlation over both reflections and all quarter turns.
 result=np.full((len(x),len(y)),-1.,np.float32)
 a=x.reshape(-1,24,24)
 for t in (a,a[:,::-1]):
  for k in range(4):
   v=np.rot90(t,k,(1,2)).reshape(x.shape)
   np.maximum(result,v@y.T,out=result)
 return result
def bits(x):
 z=dctn(x.reshape(-1,24,24),axes=(1,2),norm='ortho')[:,:8,:8].reshape(-1,64)[:,1:]
 return np.where(z>np.median(z,axis=1,keepdims=True),1.,-1.).astype(np.float32)
def difference(x,y):
 res=np.zeros((len(x),len(y)),np.float32)
 a=x.reshape(-1,24,24)
 ref=bits(y)
 for t in (a,a[:,::-1]):
  for k in range(4):
   np.maximum(res,bits(np.rot90(t,k,(1,2)))@ref.T,out=res)
 return ((63-res)/2).astype(int)
def probe(row,folder,evidence):
 uid=row['id'];assert re.fullmatch('[A-Za-z0-9_-]+',uid)
 assert all(row.get(k,'').strip() for k in keys[:7]),uid
 assert urlparse(row['source_url']).scheme=='https' and urlparse(row['source_url']).hostname
 assert not any(ch in row['license'].lower() for ch in ('missing','unknown','unclear'))
 p=(folder/row['path']).resolve()
 assert p.is_relative_to(folder.resolve()) and p.suffix.lower() in ('.jpg','.jpeg','.png','.webp')
 row['path']=p.relative_to(root).as_posix()
 digest=sha(p);row['sha256']=digest
 assert uid in evidence and digest==evidence[uid],uid
 with Image.open(p) as im:im.verify()
 with Image.open(p) as im:
  assert not getattr(im,'is_animated',False)
  raw=im.getexif();ori=raw.get(274,1)
  img=ImageOps.exif_transpose(im).convert('RGB')
  dt=str(raw.get(306,'')).strip('\x00 ')
  model=str(raw.get(272,'')).strip('\x00 ')
  row.update(width=img.width,height=img.height,orientation=ori)
  arr=img.tobytes()
  row.update(rgb_hash=hashlib.sha256(arr).hexdigest(),bytes=p.stat().st_size,captured=dt,model=model,integrity='source digest matched' if uid in evidence else 'local digest recorded')
  a=np.array(img.resize((96,96),Image.Resampling.BILINEAR),np.float32)
  row.update(dark_fraction=round(float((a.mean(2)<35).mean()),4),bright_fraction=round(float((a.mean(2)>245).mean()),4))
  assert min(img.size)>=64 and a.std()>1,uid
 row['folder']=folder.name
 return thumb(p)
def process(final):
 candidates=[];desc=[];seen=set()
 for name in sources:
  folder=root/name
  if final:assert (folder/'DONE.txt').exists(),name
  if not (folder/'candidates.csv').exists():continue
  evidence={}
  for path in list((folder/'evidence').glob('*.csv'))+list(folder.glob('*.csv')):
   if path.name=='candidates.csv':continue
   for r in read(path):
    if r.get('id') and r.get('sha256'):evidence[r['id']]=r['sha256']
  for row in read(folder/'candidates.csv'):
   uid=row['id'];assert uid.casefold() not in seen,uid;seen.add(uid.casefold())
   desc.append(probe(row,folder,evidence));candidates.append(row)
  print(name,len(candidates),'running total',flush=True)
 assert candidates
 protected={r['sha256']:r['pools'] for r in read(here/'protected.csv')}
 prior=np.load(here/'protected.npz')
 archive={r['sha256']:r for r in read(here/'archive_index.csv')}
 x=np.stack(desc)
 oldsim=similarities(x,prior['vec']);sim=similarities(x,x);np.fill_diagonal(sim,-1)
 olddist=difference(x,prior['vec']);dist=difference(x,x);np.fill_diagonal(dist,64)
 alias=re.compile(r'(?i)(?:^|[/\\ _.()-])(?:aug(?:ment(?:ed|ation)?)?|flip(?:ped)?|rotated?|rotate\d+|mirror(?:ed)?|copy\d*|shear(?:ed)?|zoom(?:ed)?)(?:$|[/\\ _.()-]|\d)')
 upstream.run()
 trace={r['id']:r for r in read(here/'upstream_trace.csv')}
 iot={r['archive_id']:r for r in read(root/'Field/archive_overlap.csv')}
 links=[];matrix=(sim>=.90)|(dist<=5)
 issues=defaultdict(list);prior_groups={};px={};bysha={}
 for i,r in enumerate(candidates):
  k=r['id'];s=r['sha256'];prev=int(oldsim[i].argmax());other=int(sim[i].argmax())
  r.update(nearest_prior=prior['names'][prev],prior_corr=round(float(oldsim[i,prev]),6),prior_phash_dist=int(olddist[i].min()),
           nearest_candidate=candidates[other]['id'],candidate_corr=round(float(sim[i,other]),6),candidate_phash_dist=int(dist[i].min()))
  reason=issues[i]
  if s in protected:reason.append('prior hash '+protected[s])
  if oldsim[i,prev]>=.90:reason.append('prior visual similarity')
  if olddist[i].min()<=5:reason.append('prior perceptual match '+prior['names'][olddist[i].argmin()])
  if alias.search(r['path']+' '+r['notes'].split('|')[0]):reason.append('possible derivative name')
  if k in ('A0058','A0064'):reason.append('possible shifted view of a different Paddy class')
  if 'jw7hp6r5gj' in r['source_url']:reason.append('Raki original/augmentation status unresolved')
  if k in trace:
   fields=trace[k]
   r['notes']+=' AACS '+fields['upstream']+'. View only.'
   if fields['upstream'] not in ('test','val'):reason.append('AACS '+fields['upstream'])
   if not fields['prior_seconds'] or int(fields['prior_seconds'])<=8:reason.append('AACS same-camera burst or time unavailable')
   for j in range(i):
    otherid=candidates[j]['id']
    if otherid in trace:
     q=trace[otherid]
     if q['camera']==fields['camera'] and fields['when'] and q['when'] and abs(int(fields['when'])-int(q['when']))<=8:matrix[i,j]=matrix[j,i]=True
  if s in archive:
   ident=archive[s];r['notes']+=' Previously unused file from an earlier project archive.'
   j=prior_groups.setdefault(ident['group'],i)
   if i!=j:matrix[i,j]=matrix[j,i]=True
  for key,lookup in [(s,bysha),(r['rgb_hash'],px)]:
   j=lookup.setdefault(key,i)
   if i!=j:matrix[i,j]=matrix[j,i]=True
  for j in range(i):
   if matrix[i,j]:
    links.append(dict(first=candidates[j]['id'],second=k,correlation=round(float(sim[i,j]),6),phash_distance=dist[i,j],exact=int(s==candidates[j]['sha256']),pixel_equal=int(r['rgb_hash']==candidates[j]['rgb_hash'])))
 # Quarantine IoT copies separately. No IoT match can displace a documented Paddy Doctor JPEG.
 for i,r in enumerate(candidates):
  if r['id'] in iot:
   meta=iot[r['id']]
   issues[i].append('Paddy Doctor recode '+meta['field_id'] if meta['strong_match']=='1' else 'IoT provenance uncertain')
   matrix[:,i]=matrix[i,:]=False
 _,groups=connected_components(matrix,directed=False)
 for g in set(groups):
  ids=np.flatnonzero(groups==g).tolist()
  best=min(ids,key=lambda j:(candidates[j]['sha256'] in archive,-candidates[j]['width']*candidates[j]['height'],candidates[j]['id']))
  contaminated=next((j for j in ids if issues[j]),None)
  for i in ids:
   r=candidates[i]
   if contaminated is not None and not issues[i]:issues[i].append('same group as withheld '+candidates[contaminated]['id'])
   elif i!=best and contaminated is None:issues[i].append('same group as '+candidates[best]['id'])
   r.update(group=candidates[best]['id'],status='withheld' if issues[i] else 'pending',reason=' | '.join(issues[i]))
   if not issues[i] and r['id'] in trace:
    r.update(status='view-only',reason='AACS upstream '+trace[r['id']]['upstream']+' reserved')
    r['notes']='View only. Reserved in AACS '+trace[r['id']]['upstream']+'. No approvals or training. '+r['notes']
   warnings=[]
   if '20838112' in r['source_url']:warnings.append('Expert reference collection. No upstream split specified.')
   if r['prior_corr']>=.85:warnings.append('Prior image similarity needs checking.')
   if .85<=r['candidate_corr']<.90:warnings.append('Similar framing within the collection.')
   if r['bright_fraction']>.25 or r['dark_fraction']>.25:warnings.append('Check exposure.')
   if warnings:r['notes']+=' '+' '.join(warnings)
 result=sorted([r for r in candidates if r['status']=='pending'],key=lambda x:(x['source'].casefold(),x['id'].casefold()))
 assert len({r['sha256'] for r in result})==len({r['rgb_hash'] for r in result})==len(result)
 assert not protected.keys()&{r['sha256'] for r in result}
 print('Coverage',Counter((r['folder'],r['status']) for r in candidates))
 print('Integrity',Counter(r['integrity'] for r in candidates))
 print('Orientation',Counter(r['orientation'] for r in candidates))
 print('Withheld',[(r['id'],r['reason']) for r in candidates if r['reason']][:15])
 print('Sources',Counter(r['source'] for r in result))
 reserved=[{k:r[k] for k in keys} for r in candidates if r['status']=='view-only']
 print('View-only', [r['id'] for r in reserved])
 write(here/'upstream_review.csv',reserved,keys)
 prefix='' if final else 'preview_'
 write(here/(prefix+'checks.csv'),candidates)
 write(here/(prefix+'pairs.csv'),links,['first','second','correlation','phash_distance','exact','pixel_equal'])
 if final:
  assert result and all(r['id'] not in iot and r['id'] not in trace for r in result)
  stage=here/'manifest.tmp'
  write(stage,[{k:r[k] for k in keys} for r in result],keys)
  os.replace(stage,root/'manifest.csv')
  print('Review manifest',len(result),sha(root/'manifest.csv'))
if __name__=='__main__':process('--final' in sys.argv)
