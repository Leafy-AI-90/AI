"""Check final identity, source provenance and camera-session risks without changing decisions."""
from reference import *
from datetime import datetime
from itertools import combinations
def generate():
 main=read(root/'manifest.csv')
 rows=read(here/'checks.csv')
 selected=[r for r in rows if r['status']=='pending']
 ids={r['id'] for r in selected}
 assert len(main)==len(selected)==len(ids)==402
 assert len({r['id'] for r in rows})==len(rows)==575
 assert {r['id']:r for r in main}=={r['id']:{k:r[k] for k in main[0]} for r in selected}
 for r in rows:assert sha(root/r['path'])==r['sha256'] and r['integrity']=='source digest matched'
 assert not {r['rgb_hash'] for r in selected}&{r['rgb_sha256'] for r in read(out/'02_Sources/JournalData/images.csv')}
 assert all(not ({r['first'],r['second']}<=ids) for r in read(here/'pairs.csv'))
 assert all(r['license']=='CC BY 4.0' for r in main)
 labels=defaultdict(list)
 for r in main:labels[r['source']].append(r)
 assert sorted(map(len,labels.values()))==[28,40,61,80,193]
 per=read(root/'Archives/evidence/Peru_metadata.csv')
 release={r['sha256'] for r in main}
 hits=[r for r in per if r['sha256'] in release]
 assert len(hits)==28 and all(r['split']=='train' and r['class']=='healthy' and r['expert_review']=='confirmed' for r in hits)
 raw={r['sha256_source'] for r in hits}
 assert len(raw)==len([r for r in per if r['sha256_source'] in raw])==28
 for n in ('20838112','25471803'):
  obj=json.loads((root/f'Archives/evidence/{n}.json').read_text(encoding='utf8'))
  assert obj['metadata']['license']['id']=='cc-by-4.0'
 doc=json.loads((root/'Field/DataCite.json').read_text(encoding='utf-8-sig'))
 assert doc['data']['attributes']['rightsList'][0]['rightsIdentifier']=='cc-by-4.0'
 paddy={r['id']:r for r in read(root/'Field/evidence.csv')}
 for r in selected:
  if r['folder']=='Field':
   q=paddy[r['id']];assert q['split']=='train' and q['sha256']==r['sha256'] and q['rgb_sha256']==r['rgb_hash']
 pairs=[]
 for a,b in combinations(selected,2):
  if a['source']!=b['source'] or not a['model'] or a['model']!=b['model'] or not a['captured'] or not b['captured']:continue
  def t(q):return datetime.strptime(q['captured'],'%Y:%m:%d %H:%M:%S')
  gap=abs((t(a)-t(b)).total_seconds())
  if gap<=8:pairs.append(dict(first=a['id'],second=b['id'],seconds=int(gap),camera_model=a['model'],note='Check for same leaf or scene'))
 write(here/'bursts.csv',pairs)
 sources=[]
 for source,items in labels.items():
  sample=items[0]
  sources.append(dict(source=source,count=len(items),source_url=sample['source_url'],license=sample['license'],label=sample['label'],
      source_notes=sample['path'].split('/')[0]+'/README.md',status='unreviewed'))
 write(here/'credits.csv',sources)
 print('Verified',len(main),sha(root/'manifest.csv'),'timing pairs',len(pairs),'unique IDs in pairs',len({v[k] for v in pairs for k in ('first','second')}))
if __name__=='__main__':generate()
