"""Fetch only the public record and archive. Verify published byte count and MD5."""
from pathlib import Path
import requests,hashlib,zipfile
url='https://zenodo.org/api/records/21140529'
r=requests.get(url,timeout=45)
r.raise_for_status()
a=r.json()
assert a['doi']=='10.5281/zenodo.21140529' and len(a['files'])==1
Path('record.json').write_bytes(r.content)
file=a['files'][0]
print(file,a['metadata']['license'],flush=True)
dest=Path('IoT-RiceMobileNet-v1.0.0.zip')
if not dest.exists():
 with requests.get(file['links']['self'],timeout=90,stream=True) as r:
  r.raise_for_status()
  with dest.with_suffix('.part').open('wb') as out:
   for data in r.iter_content(1024*512):out.write(data)
 tmp=dest.with_suffix('.part')
 assert tmp.stat().st_size==file['size'] and 'md5:'+hashlib.md5(tmp.read_bytes()).hexdigest()==file['checksum']
 tmp.replace(dest)
data=dest.read_bytes()
assert len(data)==file['size'] and 'md5:'+hashlib.md5(data).hexdigest()==file['checksum']
print('Verified',len(data),hashlib.sha256(data).hexdigest())
from collections import Counter
with zipfile.ZipFile(dest) as z:
 assert z.testzip() is None
 print(len(z.namelist()),Counter(str(Path(k).parent) for k in z.namelist()).most_common(15))
 print([k for k in z.namelist() if 'healthy/' in k][:5])
 print([k for k in z.namelist() if k.endswith('.md')])
