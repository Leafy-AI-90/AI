from pathlib import Path
import csv,json,hashlib,re
from assemble import read,export_check,check_one
from tempfile import TemporaryDirectory
manifest=[]
for doc in ['README.md','PROTOCOL.md']:
    for url in re.findall(r'\]\(([^)]+)\)',Path(doc).read_text(encoding='utf-8-sig')):
        if '://' not in url:assert Path(url).exists(),url
draft=read('review/drafts.json');stats=read('review/summary.json')
assert stats['version']==draft['version'] and stats['pending']==474
test=dict(schema=3,version=draft['version'],parent=draft['parent'],photos=[])
for p in draft['photos']:
    leaves=[dict(id=i,xy=l['xy'],tap=l['tap'],memo='',state='pending') for i,l in enumerate(p['leaves'],1)]
    test['photos'].append(dict(id=p['id'],sha=p['sha'],width=p['w'],height=p['h'],leaves=leaves))
with TemporaryDirectory(dir='review') as temp:
    f=Path(temp)/'test.json';f.write_text(json.dumps(test),encoding='utf8')
    export_check(f)
for f in sorted(Path('.').rglob('*')):
    if not f.is_file() or f.name=='CHECKSUMS.csv' or '_work' in str(f) or f.suffix in ('.npz','.log') or (f.parent.name=='guides' and f.suffix=='.jpg'):continue
    manifest.append([f.as_posix(),f.stat().st_size,hashlib.sha256(f.read_bytes()).hexdigest()])
with open('CHECKSUMS.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['path','bytes','sha256']);w.writerows(manifest)
print('Verified file links, pending export and manifest entries',len(manifest))
