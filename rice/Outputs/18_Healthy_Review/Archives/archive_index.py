"""Inspect remote ZIP central directories, with no extraction or execution of code."""
import io,json,requests,zipfile,time,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
def sources():
 for ident in ['25471803','20838112']:
  data=json.loads(Path('evidence/'+ident+'.json').read_text())
  for f in data['files']:
   if f['key'].startswith(('images_train_healthy_part','golden_standard.zip')):yield f
def retrieve(f,a,b):
 for retry in range(3):
  try:
   with requests.get(f['links']['self'],headers={'Range':f'bytes={a}-{b}'},timeout=40,stream=True) as r:
    if r.status_code!=206 or r.headers['content-range']!=f"bytes {a}-{b}/{f['size']}":raise RuntimeError((r.status_code,r.headers.get('content-range')))
    data=r.content
    assert len(data)==b-a+1
    return data
  except Exception:
   if retry==2:raise
   time.sleep(3*(retry+1))
class Directory(io.RawIOBase):
 def __init__(self,f):
  self.f=f
  self.pos=0
  self.length=f['size']
  self.start=self.length-300000
  name=Path('evidence',f['key']+'.tail')
  if not name.exists():name.write_bytes(retrieve(f,self.start,self.length-1))
  self.tail=name.read_bytes()
 def seek(self,offset,whence=0):
  self.pos=[0,self.pos,self.length][whence]+offset
  return self.pos
 def tell(self):return self.pos
 def read(self,n=-1):
  end=self.length if n<0 else min(self.pos+n,self.length)
  start=self.pos;self.pos=end
  if end<=start:return b''
  if start>=self.start:return self.tail[start-self.start:end-self.start]
  return retrieve(self.f,start,end-1)
def members(f):
 with zipfile.ZipFile(Directory(f)) as z:return z.infolist()
def inspect(f):
 info=members(f)
 print(f['key'],len(info),Counter(str(Path(i.filename).parent) for i in info).most_common(18),[(i.filename,i.file_size) for i in info if 'healthy' in i.filename.lower()][:3],[(i.filename,i.file_size) for i in info][-2:])
if __name__=='__main__':
 with ThreadPoolExecutor(3) as pool:list(pool.map(inspect,sources()))
