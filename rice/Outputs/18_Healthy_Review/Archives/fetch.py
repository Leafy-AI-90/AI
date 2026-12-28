from pathlib import Path
import hashlib,requests,concurrent.futures,time,json
from PIL import Image
from io import BytesIO
base='https://api.github.com/repos/eimran/IoT-RiceMobileNet/git/trees/v1.0.0?recursive=1'
r=requests.get(base,timeout=20);r.raise_for_status()
tree=r.json()
files=[i for i in tree['tree'] if i['path'].startswith('images/healthy/') and i['path'].endswith('.jpg')]
print(len(files),len(set(i['sha'] for i in files)),flush=True)
Path('evidence').mkdir(exist_ok=True)
Path('evidence/v1.json').write_text(json.dumps(dict(source=base,tree=tree['sha'],files=files),indent=2))
def fetch(i):
 fn=Path('evidence',i['sha']+'.blob')
 for attempt in range(3):
  try:
   if fn.exists(): b=fn.read_bytes()
   else:
    req=requests.get('https://raw.githubusercontent.com/eimran/IoT-RiceMobileNet/v1.0.0/'+i['path'],timeout=20)
    req.raise_for_status()
    b=req.content
   assert hashlib.sha1(('blob %d\0'%len(b)).encode()+b).hexdigest()==i['sha']
   Image.open(BytesIO(b)).verify()
   if not fn.exists():fn.write_bytes(b)
   return 1
  except Exception as e:
   if attempt==2:print(i['path'],e);return 0
   time.sleep(2)
with concurrent.futures.ThreadPoolExecutor(7) as p:print('Retrieved',sum(p.map(fetch,{i['sha']:i for i in files}.values())))
