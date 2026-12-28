from pathlib import Path
from urllib.parse import unquote
import re,json,hashlib,csv
from PIL import Image
r=Path(__file__).resolve().parents[1]
def rd(path):return (r/path).read_text(encoding='utf-8-sig')
def check(s):
 if s.startswith('https://'):return
 p=(r/unquote(s)).resolve()
 assert p.is_file() and p.is_relative_to(r.parent),p
 if p.suffix=='.jpg':
  with Image.open(p) as im:im.verify()
for p in re.findall(r'\]\(([^)]+)\)',rd('README.md')):check(p)
if (r/'Review.html').exists():
 html=rd('Review.html')
 batch=json.loads(html.split('<script>const batch=')[1].split(';</script>')[0])
 assert hashlib.sha256((r/'Style_manifest.csv').read_bytes()).hexdigest()==batch['hash']
 assert len(batch['photos'])==len(list(csv.DictReader((r/'Style_manifest.csv').open(encoding='utf8'))))
 for q in batch['photos']:
  check(q['link']);check(q['thumb']);assert q['id']!='N0003'
 for q in batch['refs']:check(q['path'])
 for link in re.findall(r'href="([^"]+)"',html):check(link)
 print('All gallery entries linked correctly', [q['id'] for q in batch['photos']])
print('All local links passed')
for url in re.findall(r'\]\(([^)]+)\)',rd('Historical/README.md')):
 if not url.startswith('http'):check('Historical/'+url)
hist=rd('Historical/Review.html')
items=json.loads(hist.split('<script>const batch=')[1].split(';</script>')[0])['photos']
for q in items:
 for k in ['link','thumb']:check('Historical/'+q[k])
for link in re.findall(r'href="([^"]+)"',hist):check('Historical/'+link)
assert len(items)==477 and sum(bool(q['zen']) for q in items)==41
assert {q['id'] for q in items if q['zen']}=={q['id'] for q in csv.DictReader((r/'Audit/zenodo_fit.csv').open(encoding='utf-8-sig'))}
print('Historical links, previews and 41 identities verified.')

