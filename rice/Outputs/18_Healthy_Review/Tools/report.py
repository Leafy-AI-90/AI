"""Construct the separate, static excluded index. Check the complete offline package."""
from pathlib import Path
from urllib.parse import quote,unquote,urlsplit
from PIL import Image,ImageOps
from collections import Counter,defaultdict
from html import escape as e
import csv,json,re,hashlib
root=Path(__file__).resolve().parent.parent
def read(p):return p.read_text(encoding='utf-8-sig')
def rows(f):
 with (root/f).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,txt):p.write_text(txt,encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
checked=rows('Audit/checks.csv')
approved_set=rows('manifest.csv')
live={q['id']:q for q in approved_set}
assert len(approved_set)==len(live)
assert set(live)=={q['id'] for q in checked if q['status']=='pending'}
off={q['id']:q for q in checked if q['status']!='pending'}
assert not set(live)&set(off)
ex=root/'Excluded';pre=ex/'Previews'
pre.mkdir(parents=True,exist_ok=True)
groups=defaultdict(list)
for q in off.values():groups[q['source']].append(q)
text="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="referrer" content="no-referrer"><title>Excluded photos · Leafy AI</title>
<style>body{background:#f5f6f3;margin:25px auto;max-width:1350px;padding:0 18px;font:15px/1.5 'Segoe UI',sans-serif;color:#23332f}h1,h2{letter-spacing:-.03em}h2{font-size:21px;margin-top:34px}a{color:#195843}section{display:grid;grid-template-columns:repeat(auto-fill,minmax(225px,1fr));gap:12px}article{background:white;border-radius:12px;padding:10px 14px 15px;overflow-wrap:anywhere}img{width:100%;height:205px;object-fit:contain;background:#f8f8f8;border-radius:7px}article p{font-size:14px;margin:6px 0}summary{cursor:pointer;font-size:13px}code{font-size:11px}header{background:#f8e9cb;padding:12px 22px;border-radius:12px}nav a{display:block;padding:5px}</style>
<header><h1>Excluded photographs · View only</h1>
<p>These originals are outside the review queue. AACS overlap, uncertain provenance, previous use or duplicate views prevent treating them as fresh images. No decisions, training or mask annotations are available here.</p>
<p>Select a thumbnail for the original. The review app covers a separate set of <a href="../Review.html">pending candidates</a>.</p></header><nav>"""
for j,(source,items) in enumerate(sorted(groups.items())):
 text+=f'<a href="#g{j}">{e(source)} · {len(items)}</a>'
text+='</nav>'
for j,(source,items) in enumerate(sorted(groups.items())):
 text+=f'<h2 id="g{j}">{e(source)} · {len(items)}</h2><section>'
 for q in sorted(items,key=lambda q:q['id']):
  p=(root/q['path']).resolve()
  assert p.is_relative_to(root) and sha(p)==q['sha256']
  t=pre/(q['sha256'][:28]+'.jpg')
  with Image.open(p) as im:
   if im.format=='JPEG':im.draft('RGB',(400,400))
   out=ImageOps.exif_transpose(im).convert('RGB');out.thumbnail((400,400));out.save(t,quality=86)
  assert q['source_url'].startswith(('https://','http://'))
  text+=f'<article><a href="../{quote(q["path"])}" target="_blank" rel="noopener"><img alt="{e(q["id"])}" src="Previews/{t.name}" loading="lazy"><b>{e(q["id"])}</b></a><p>{e(q["reason"])}</p><details><summary>File and credits</summary><p><a href="{e(q["source_url"])}" target="_blank" rel="noopener noreferrer">{e(q["license"])}</a></p><code>{e(q["path"])}<br>{q["sha256"]}</code></details></article>'
 text+='</section>'
write(ex/'index.html',text+'</html>')
print('View-only',len(off),Counter(q['source'] for q in off.values()))
assert len([q for q in off if q.startswith('JH')])==70 and {f'A{i:04}' for i in range(1,101)}<=set(off)
app=read(root/'Review.html')
batch=json.loads(app.split('<script>const batch=')[1].split(';</script>')[0])
assert not batch['test'] and sha(root/'manifest.csv')==batch['hash']
assert len(batch['photos'])==len(live)
def verify_path(url,base=root):
 url=urlsplit(url)
 if url.scheme:return
 if not url.path:return
 path=(base/unquote(url.path)).resolve()
 assert path.is_relative_to(root) and path.is_file(),path
for q,r in zip(batch['photos'],approved_set):
 assert all(q[k]==v for k,v in r.items())
 for asset in ['original','thumb','display']:verify_path(q[asset])
 assert q['source_url'].startswith(('https://','http://'))
assert all('__'+k+'__' not in app for k in ['STYLE','SCRIPT','PAYLOAD'])
for folder in ['ContactSheets','Excluded']:
 page=root/folder/'index.html'
 for link in re.findall(r'(?:src|href)="([^"]+)"',read(page)):verify_path(link,page.parent)
for p in [*(root/'ContactSheets').glob('*.jpg'),*pre.glob('*.jpg')]:
 with Image.open(p) as im:im.verify()
n=len(live);sheets=(n+19)//20
assert len(list((root/'ContactSheets').glob('*.jpg')))==sheets
assert set(unquote(i) for i in re.findall('Review.html#id=([^"]+)',read(root/'ContactSheets'/'index.html')))==set(live)
filename='Healthy_review_'+batch['hash'][:10]+'.json'
print('Live',n, 'Filename',filename)
counts=Counter((q['source'],q['label'],q['license']) for q in approved_set)
def clean(s):return s.replace('|','\\|')
table='\n'.join(f'| {clean(a)} | {clean(b)} | {clean(c)} | {n} |' for (a,b,c),n in sorted(counts.items()))
links=' · '.join('['+k+']('+k+'/README.md)' for k in ['Journals','Field','Archives','Audit'] if (root/k/'README.md').is_file())

doc=f"""# Healthy rice photographs for review

[Open the review app](Review.html) · [Preview every source](Overview.jpg) · [Browse {sheets} contact sheets](ContactSheets/index.html) · [Inspect the first sheet](ContactSheets/Sheet_01.jpg)

**{n} pending candidates. No pre-approvals or training.** The dataset labels describe whole photographs. They do not verify plant health or provide leaf outlines. A leaf-first segmentation stage still needs reviewed pixel masks.

## Review

1. Open **Review.html** locally and keep this folder together. Select a thumbnail or search for an ID. Inspect the whole scene, including margins, tips, spots, damage and neighboring leaves. Click the photo to zoom, drag to pan or select **Open original**.
2. **Approve** a credible healthy rice candidate. **Reject** an unsuitable image. **Hold** anything uncertain and note why. **Leaf only** is a Hold for possible later outline annotation. It does not count as healthy.
3. Choose **Export decisions → Download JSON**. Keep `{filename}` for handoff. It includes pending rows even when the list is filtered. Use the manual backup text if downloads are blocked. CSV is a spreadsheet copy.
4. **Import** checks the batch fingerprint, image IDs and hashes before asking to replace decisions. Use one tab. Browser storage is local and can be unavailable for file URLs. Back up before switching browsers, moving files or closing the review.

Arrow keys navigate. A approves, R rejects, H holds, L marks leaf only and U restores Pending. F expands, + and − zoom, and 0 fits. Notes survive decision changes.

The filter under **Audit notes** identifies 13 files visually similar to prior project photos, 10 with similar framing in this batch and 2 with possible exposure issues. These overlap across 17 photos. They require inspection. Similarity alone does not establish duplication. A separate [capture ledger](Audit/bursts.csv) lists 10 pairs recorded within eight seconds on the same camera model. Check for repeated scenes before counting them separately.\n\n## Sources

| Collection | Source label | Stated license | Pending |
|---|---|---|---:|
{table}

[Photo manifest and SHA-256](manifest.csv) · [Dataset credits](Audit/credits.csv) · [Audit decisions](Audit/checks.csv) · [Excluded originals, view only](Excluded/index.html)

{len(off)} photos are shown separately for inspection, including the Hasan and IoT collections. These have no approval controls and never appear in decision exports. Source-specific provenance and exclusions are documented below.

{links}

## Reproducibility

Batch SHA-256 `{batch['hash']}`

The offline gallery embeds this manifest. Originals stay in the source folders. Thumbnails use EXIF orientation where present. [Build script](Tools/build_review.py) generates previews, contact sheets and the app. [Package checks](Tools/report.py) validate files, gallery membership and links. [Isolated logic tests](Tools/qa.cjs) exercise navigation, filters, notes, state restoration and export/import without opening a user profile.

The JSON schema is `leafy.healthy.v1`. Join by ID and SHA-256 against the manifest. Only an explicit `Approved` decision with `leaf_only=false` can identify a healthy candidate. Approval alone does not initiate training.
"""
for target in re.findall(r'\]\(([^)]+)\)',doc):verify_path(target)
write(root/'README.md',doc)
path=root.parent/'README.md'
idx=read(path)
if '18_Healthy_Review/README.md' not in idx:
 assert '[Multiscale comparison]' in idx
 write(path,idx.replace('[Multiscale comparison]','[Healthy photo review](18_Healthy_Review/README.md) · [Open gallery](18_Healthy_Review/Review.html) · [Multiscale comparison]',1))
print('Verified',sheets,'contact sheets. Review and view-only galleries disjoint. All local targets present.')

