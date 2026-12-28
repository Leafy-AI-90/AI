"""Alternative for a stalled whole-file transfer."""
from pathlib import Path
import requests,hashlib,json,time
from concurrent.futures import ThreadPoolExecutor
p=Path("IoT-RiceMobileNet-v1.0.0.zip")
f=json.loads(Path("record.json").read_text())['files'][0]
def getchunk(offset):
 end=min(offset+5000000,f['size'])-1
 for attempt in range(3):
  try:
   with requests.get(f['links']['self'],headers={'Range':f'bytes={offset}-{end}'},stream=True,timeout=35) as r:
    assert r.status_code==206 and r.headers['content-range']==f"bytes {offset}-{end}/{f['size']}",(r.status_code,r.headers)
    b=r.content
    assert len(b)==end-offset+1
    print(offset,len(b),flush=True)
    return b
  except Exception:
   if attempt==2:raise
   time.sleep(2)
if not p.exists():
 with ThreadPoolExecutor(4) as pool:data=b''.join(pool.map(getchunk,range(0,f['size'],5000000)))
 assert 'md5:'+hashlib.md5(data).hexdigest()==f['checksum']
 if not p.exists():p.write_bytes(data)
print('verified',p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest())
