from sheets import *
import requests
treepath=Path('github_tag.json')
if not treepath.exists():
 response=requests.get('https://api.github.com/repos/eimran/IoT-RiceMobileNet/git/trees/v1.0.0?recursive=1',timeout=25)
 response.raise_for_status()
 treepath.write_bytes(response.content)
tree=json.loads(treepath.read_text())
assert not tree['truncated'] and tree['sha'].startswith('89ed9f1')
entries={r['path']:r['sha'] for r in tree['tree'] if r['type']=='blob' and r['path'].startswith('images/')}
protected={i['sha256']:i['pools'] for i in read(prior/'Audit/protected.csv')}
gallery={i['sha256']:i['id'] for i in read(prior/'manifest.csv')}
matches=[]
with zipfile.ZipFile(zpath) as z:
 for n in z.namelist():
  if '/images/' not in n or n.endswith('/'):continue
  path=n.split('/',1)[1]
  b=z.read(n)
  gitsha=hashlib.sha1(('blob %d\0'%len(b)).encode()+b).hexdigest()
  assert gitsha==entries.pop(path)
  with Image.open(io.BytesIO(b)) as im:
   im.load()
   dims=im.size
  matches.append(dict(member=n,source_label=path.split('/')[1],git_blob_verified=gitsha,sha256=sha(b),width=dims[0],height=dims[1],
                      protected_exact=protected.get(sha(b),''),round18_gallery_exact=gallery.get(sha(b),'')))
 assert not entries and len(matches)==773
 readme=z.read(next(n for n in z.namelist() if n.endswith('/README.md'))).decode('utf-8-sig')
 print(readme[-1000:])
write('all_photos.csv',matches)
print('gallery exact',Counter(r['source_label'] for r in matches if r['round18_gallery_exact']))
print('protected exact',Counter(r['source_label'] for r in matches if r['protected_exact']))
print('actual',Counter((r['width'],r['height']) for r in matches if r['source_label']=='healthy'))
rows=read('comparison.csv')
for r in rows:
 i=int(r['id'][1:])
 note='Multiple blades occupy the frame'
 if i in (3,17,20,32,50,63,67,68,70,76,78,79,80,82,85,86):note='Wide field or canopy with many blades'
 if i in (25,36,41,45,46,51,55,71,73,74,75,77,91,99,100,105):note='Nearer blades present but multiple leaves remain in frame'
 r.update(source_label='healthy',visual_review='full-frame sheet',framing_note=note,single_leaf_closeup='no',use='evidence only')
write('manifest.csv',rows)
print('counts',Counter(r['framing_note'] for r in rows))
print('field distinct',len(set(r['sha256'] for r in rows if float(r['field_corr'])>=.99)))
print('prior caution',[(r['id'],r['nearest_protected'],r['prior_corr']) for r in rows if float(r['prior_corr'])>=.85])
