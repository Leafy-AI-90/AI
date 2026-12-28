from urllib.request import urlopen,Request
from pathlib import Path
import zipfile,hashlib,json,shutil
d=json.loads(Path('zenodo.json').read_text())
f=next(x for x in d['files'] if x['key']=='ORYSA_healthy leaves.zip')
print(d['metadata']['creators'],f['links'],flush=True)
p=Path('ORYSA_healthy.zip')
if not p.exists() or p.stat().st_size!=f['size']:
 for u in (f['links']['self'],'https://zenodo.org/records/17175416/files/ORYSA_healthy%20leaves.zip?download=1'):
  try:
   with urlopen(Request(u,headers={'User-Agent':'RiceLeafResearch/1.0'}),timeout=90) as r,p.open('wb') as h:
    print(r.status,r.headers.get('Content-Length'),flush=True)
    shutil.copyfileobj(r,h,1024*128)
   if p.stat().st_size==f['size']:break
  except Exception as e:print(u,e,flush=True)
assert p.stat().st_size==f['size']
with p.open('rb') as h:assert 'md5:'+hashlib.file_digest(h,'md5').hexdigest()==f['checksum']
z=zipfile.ZipFile(p)
print('verified',len(z.namelist()),z.namelist()[:8],flush=True)
