"""Separate post-hoc routing analysis. No default or tuning changes."""
from pathlib import Path
import sys,io,csv,json,hashlib,importlib.util,time,os
from PIL import Image,ImageOps
from zipfile import ZipFile
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import numpy as np
here=Path(__file__).resolve().parent
root=here.parent;out=root.parent;dest=here/'Routing'
dest.mkdir(exist_ok=True)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
 with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
 with (dest/name).open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
 sys.modules[name]=m;spec.loader.exec_module(m);return m
def run():
 start=time.monotonic()
 path=root/'Routing/route.py'
 assert sha(path)==sys.argv[1].lower()
 sys.path.insert(0,str(path.parent));rule=module('route20',path)
 rows=read(here/'photos.csv');assert len(rows)==970
 archive={q['id']:root/'Data'/q['path'] for q in read(root/'Data/manifest.csv') if q['split']!='train'}
 screen={q['id']:out/'02_Sources/JournalData'/q['path'] for q in read(out/'09_Reviewed/Benchmark/res512_screen.csv')}
 from data import ds
 d=ds();held={q['id']:d.read(q['photo']) for q in d.rows if q['role'] in ('primary','challenge','external')}
 assert (len(archive),len(screen),len(held))==(28,894,48)
 hashes={(q['group'],q['id']):q['rgb_sha'] for q in read(here/'controls.csv')+read(here/'held_controls.csv')}
 def one(q):
  uid,group=q['id'],q['group'];photo=archive[uid] if group=='archive' else (screen[uid] if group=='screen' else io.BytesIO(held[uid]))
  with Image.open(photo) as src:im=ImageOps.exif_transpose(src).convert('RGB')
  assert hashlib.sha256(im.tobytes()).hexdigest()==hashes[group,uid]
  use=rule.use(im)
  assert use in [True,False]
  result={k:q[k] for k in ('group','id','label','group_id','reason','preview')}
  result.update(route=int(use),joint_veto=int(q['joint_veto']))
  for name in ['control','multi']:
   result[name]=int(q[name]);result[name+'_route']=int(q[name] if use else q['joint_veto'])
  return result
 with ThreadPoolExecutor(4) as pool:
  table=[]
  for q in pool.map(one,rows):
   table.append(q)
   if len(table)%200==0:print('routed',len(table),round(time.monotonic()-start,2),flush=True)
 save('photos.csv',table)
 assert sha(path)==sys.argv[1].lower()
 results=[]
 for group,lab in sorted({(r['group'],r['label']) for r in table}):
  selected=[r for r in table if (r['group'],r['label'])==(group,lab)]
  for key in ['joint_veto','control','multi','control_route','multi_route']:
   flagged=[r for r in selected if r[key]]
   missed=[r['id'] for r in selected if r['joint_veto'] and not r[key]]
   results.append(dict(group=group,label=lab,method=key,n=len(selected),routed=sum(r['route'] for r in selected),eligible=sum(r['route'] and r['reason']=='local' for r in selected),positive=len(flagged),groups=len({r['group_id'] for r in selected}),flag_groups=len({r['group_id'] for r in flagged}),removed='|'.join(missed)))
 save('summary.csv',results)
 for q in results:
  if q['method'].endswith('route'):print(q,flush=True)
 for n in (128,512):
  def load(name):
   with np.load(here/f'Masks/{name}_{n}.npz') as f:return list(f['ids']),f['pred']
  ids,base=load('joint_veto')
  bm=[x for x in table if x['group']=='benchmark']
  assert ids==[x['id'] for x in bm]
  for k in ('multi','control'):
   otherid,other=load(k)
   assert ids==otherid and np.array_equal(np.where(np.array([r['route'] for r in bm],bool)[:,None,None],other,base),base)
 (dest/'complete.json').write_text(json.dumps(dict(sha=sha(path),n=len(table),seconds=time.monotonic()-start,mask_identical=True),indent=2))
if __name__=='__main__':run()
