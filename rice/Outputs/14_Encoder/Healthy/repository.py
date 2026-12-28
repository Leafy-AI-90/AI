from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import quote
import json,hashlib,re,concurrent.futures,time
j=json.loads(Path('tree.json').read_text())
basedir=Path('AACS');basedir.mkdir(exist_ok=True)
base='https://raw.githubusercontent.com/ai-agriculture-circuits-and-systems/rice_leaf_disease_classification/'+j['sha']+'/'
entries={i['path']:i for i in j['tree'] if i['type']=='blob'}
prefix='rice_leaves/healthy_rice_leaf/'
def fetch(path):
 m=entries[path];p=basedir/Path(path).name
 if not p.exists():
  for k in range(2):
   try:
    with urlopen(Request(base+quote(path),headers={'User-Agent':'RiceLeafResearch/1.0'}),timeout=20) as r:b=r.read()
    break
   except Exception as e:
    if k:print(p,e,flush=True);return
    time.sleep(1)
 else:b=p.read_bytes()
 assert len(b)==m['size'] and hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==m['sha']
 if not p.exists():p.write_bytes(b)
 return b
if __name__=='__main__':
 for n in ['LICENSE','README.md']+[prefix+'sets/'+s+'.txt' for s in ['train','val','test']]:
  b=fetch(n);print(n,b[:160],flush=True)
