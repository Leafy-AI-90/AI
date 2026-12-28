"""Reconcile rendered artifact payloads, cohort identities, and independent stored decisions."""
from pathlib import Path
from urllib.parse import unquote
import re,csv,json,base64,hashlib
import numpy as np
here=Path(__file__).resolve().parent
def read(path):
 with open(path,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def verify(path):
 m=(path/'Review/Masks.html').read_text(encoding='utf-8')
 data=json.loads(m.split('const data=',1)[1].split(',modes=',1)[0])
 arms=['joint_veto']+json.loads(m.split(',modes=',1)[1].split(',get=id',1)[0])
 assert len(data)==48
 for n in [128,512]:
  for k in arms:
   with np.load(path/f'Masks/{k}_{n}.npz') as z:
    pred=z['pred']
    for j,uid in enumerate(z['ids']):
     saved=np.unpackbits(np.frombuffer(base64.b64decode(data[uid][str(n)][k]['mask']),dtype=np.uint8),bitorder='little')
     assert np.array_equal(saved,pred[j].ravel())
 for h in (path/'Review').glob('*.html'):
  for local in re.findall(r'(?:href|src)="([^\"]+)"',h.read_text(encoding='utf-8')):
   if not local.startswith('data:'):assert (h.parent/unquote(local)).exists(),local
 meta=json.loads((path/'decision.json').read_text(encoding='utf-8-sig'))
 for f,digest in meta['results'].items():
  assert hashlib.sha256((path/f).read_bytes()).hexdigest()==digest
 photos=read(path/'photos.csv')
 archive=read(path/'archive_photos.csv')
 assert len(photos)==942 and len(archive)==28
 assert len(set((r['group'],r['id']) for r in photos+archive))==970
 for r in photos+archive:
  assert int(r['joint_veto'])==int(r['flag']) and int(r['Both'])==int(r['flag'])-int(r['veto'])
 for r in read(path/'summary.csv')+read(path/'archive_summary.csv'):
  sample=[q for q in photos+archive if q['group']==r['group'] and q['label']==r['label']]
  ids={q['id'] for q in sample if int(q[r['model']])}
  old={q['id'] for q in sample if int(q['joint_veto'])}
  assert len(ids)==int(r['alerts']) and len(old-ids)==int(r['lost']) and len(ids-old)==int(r['gained'])
 print(path.name,'384 displayed masks, scores, 970 photos and review links passed')
if __name__=='__main__':
 verify(here)
 sub=here.parent/'Supplement'
 if (sub/'Review/Masks.html').exists():verify(sub)
