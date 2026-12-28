"""Trace potential Hasan aliases against published AACS split metadata."""
from reference import *
from datetime import datetime
def capture(s):
 try:return int(datetime.strptime(s,'%Y:%m:%d %H:%M:%S').timestamp())
 except:return None
def run():
 d=extra/'AACS'
 tree=json.loads((extra/'tree.json').read_text(encoding='utf-8-sig'))
 paths=defaultdict(list)
 for r in tree['tree']:
  if 'healthy_rice_leaf/images/' in r['path'] and r['type']=='blob':paths[r['sha']].append(r['path'])
 parts={k:set((d/(k+'.txt')).read_text().splitlines()) for k in ['test','train','val']}
 pm=read(extra/'extra_decisions.csv')
 roster={r['sha']:r['role'] for r in read(out/'17_Multiscale/Training/logs/roster.csv')}
 old15={r['sha'] for r in read(out/'15_Boundaries/Training/logs/train.csv')}
 prior={r['sha256']:r for r in read(here/'protected.csv')}
 checks=[];items=[r for r in read(root/'Journals/candidates.csv') if 'hx6f852hw4' in r['source_url']]
 for r in items:
  p=root/'Journals'/r['path']
  b=p.read_bytes()
  key=hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest();h=hashlib.sha256(b).hexdigest()
  names=paths[key]
  assignments=sorted({k for k,v in parts.items() for f in names if Path(f).stem in v})
  with Image.open(p) as im:
   ex=im.getexif()
   camera=str(ex.get(272,'')).strip('\x00 ')
   when=capture(str(ex.get(306,''))) or capture(str(ex.get_ifd(34665).get(36867,'')))
  gaps=sorted([(abs(int(float(z['stamp']))-when),z['id']) for z in pm if when and z['stamp'] and z['camera']==camera])
  checks.append(dict(id=r['id'],sha256=h,git_blob=key,upstream=' '.join(assignments) or 'unresolved',member=' | '.join(names),
      prior_hash=int(h in prior),training15=int(h in old15),role17=roster.get(h,''),camera=camera,when=when or '',prior_seconds=gaps[0][0] if gaps else '',prior_id=gaps[0][1] if gaps else ''))
 print(Counter((r['upstream'],r['training15'],r['role17']) for r in checks))
 if checks:write(here/'upstream_trace.csv',checks)
if __name__=='__main__':run()
