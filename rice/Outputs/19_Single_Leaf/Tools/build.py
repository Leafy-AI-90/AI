"""Prepare a style-only review after the human-readable visual checks. Never ingest a training label."""
from reference import *
from PIL import ImageOps
from urllib.parse import quote
from html import escape
from collections import Counter
import re
here=r/'Tools'
def rd(path):return path.read_text(encoding='utf-8-sig')
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def put(path,text):path.write_text(text,encoding='utf8')
def compare(batch):
 ordered=batch['photos']
 ids=[p['id'] for p in ordered]
 if len(ids)<3:return
 chosen=[]
 for preferred in [['N0004','N0001'],['N0008','N0011'],['N0006','N0007']]:
  options=[q for q in preferred+ids if q in ids and q not in chosen]
  chosen.append(options[0])
 canvas=Image.new('RGB',(1200,916),'#f4f6f2');g=ImageDraw.Draw(canvas)
 txt(g,(26,15),'Single-leaf close-ups',33)
 txt(g,(26,62),'New review candidates    /    source label Healthy    /    decisions pending',20)
 txt(g,(26,490),'Actual training inputs    /    compare framing and texture only',20)
 for i in range(6):
  x=24+i%3*386;y=100+i//3*425
  g.rounded_rectangle((x,y,x+378,y+376),9,fill='white',outline='#d6e3da')
  if i<3:
   title=chosen[i];photo=Image.open(r/ordered[ids.index(title)]['thumb'])
  else:
   q=row([177,249,387][i-3]);title=q['id']+'   /   '+('Healthy' if i==5 else 'Blast')
   photo=pic(q)
  photo.thumbnail((342,323));canvas.paste(photo,(x+189-photo.width//2,y+168-photo.height//2))
  txt(g,(x+15,y+336),title,20);photo.close()
 canvas.save(r/'Comparison.jpg',quality=95)

def assemble():
 manifest=r/'Audit/manifest.csv'
 candidates=csvread(manifest)
 seen=csvread(o/'18_Healthy_Review/Audit/checks.csv')
 oldsha={q['sha256'] for q in seen}|{q['sha'] for q in trainrows}
 oldids={q['id'] for q in seen}|{q['id'] for q in trainrows}
 vetted=csvread(r/'Style_checks.csv')
 assert {q['id'] for q in vetted}>={q['id'] for q in candidates}
 keep={q['id'] for q in vetted if q['display']=='yes'}
 selected=[q for q in candidates if q['id'] in keep]
 assert len(selected)==len({q['sha256'] for q in selected})
 refs=[]
 for n in [177,249,6,81,5,164,387,425,389]:
  q=row(n);kind={'Blast':'Blast · full mask','approved':'Blast · approved partial','Healthy':'Healthy · image label'}[q['kind']]
  path=f'Tools/example_{n}.jpg'
  assert (r/path).is_file()
  refs.append(dict(path=path,group=kind,id=q['id'],source=q['source'],title=q['id'].split('/')[-1].split('.')[0]+' · '+q['source']))
 links=' · '.join(f'[{name}]({p})' for name,p in [('Independent audit','Audit/README.md'),('Local evidence','Local/README.md'),('Additional datasets','NewSources/README.md'),('Separate Zenodo 21140529 inspection','Zenodo21140529/README.md')] if (r/p).is_file())
 details="""## Historical training photos

[Review all 477](Historical/Review.html) · [Only the 218 healthy-labelled photos](Historical/Healthy.html) · [Zenodo visual matches](Historical/Counterparts.html) · [Per-run records](Historical/README.md)

These separate retrospective decisions do not revise past annotation reviews. The [composition audit](Audit/composition.csv) identified 191 historical healthy-labelled photos with multiple blades, 17 with one dominant blade amid other vegetation and 10 isolated single blades.

## Training references

[Target examples](Training_style.jpg) · [Reference IDs and hashes](Training_style.csv) · [Random sample](Training_range.jpg) · [Sample IDs and hashes](Training_range.csv)

The target sheet contains nine whole frames selected for one prominent blade. The random sheet samples 24 full-mask blast images, 24 healthy-labelled images and 24 approved partials with seed 19. Both sheets use the actual aspect-preserving training inputs from the [multiscale fit split](../17_Multiscale/Training/logs/roster.csv). The random sample shows older healthy examples with several blades. The target is the stricter single-blade framing requested for this review.

## Prior batch

All 402 previous review photographs are [excluded from training](Round18_excluded.csv) following the batch rejection. This exclusion is recorded separately from any browser decisions. No prior files were changed. The additional 173 originals previously set aside are outside this queue too.

"""
 details+="## Zenodo 21140529\n\n[Healthy and blast photo examples](Zenodo21140529/sheets/healthy_vs_blast.jpg) · [Archive checks](Zenodo21140529/comparison.csv)\n\nThe independent [full archive inspection](Zenodo21140529/README.md) found zero eligible single-leaf close-ups in [110 healthy-labelled files](Zenodo21140529/all_healthy.jpg). The illustrated healthy scenes show several blades in a canopy. Nearby blast examples often show one blade in close-up. Mixing these groups without checking framing could let a model use scene type to distinguish labels. The archive is separate from the style queue.\n\n"+links+'\n'
 if not selected:
  put(r/'README.md','# Single-leaf style review\n\nNo new image cleared the one-leaf close-up criteria. The reference sheets below are existing training photos. No decision queue or training was created.\n\n'+details)
  return
 write(r/'Style_manifest.csv',selected)
 batch=dict(hash=digest(r/'Style_manifest.csv'),photos=[],refs=refs)
 pre=r/'Preview';pre.mkdir(exist_ok=True)
 for q in selected:
  path=(r/q['path']).resolve()
  assert path.is_relative_to(r) and path.is_file() and digest(path)==q['sha256']
  assert q['id'] not in oldids and q['sha256'] not in oldsha
  assert 'Zenodo21140529' not in path.parts
  assert not re.search(r'21140529',q['source_url'])
  with Image.open(path) as im:
   assert im.format in ('JPEG','PNG','WEBP')
   t=ImageOps.exif_transpose(im).convert('RGB')
   t.thumbnail((620,620),Image.Resampling.LANCZOS)
   thumb=pre/(q['sha256']+'.jpg');t.save(thumb,quality=92)
  batch['photos'].append(dict(q,link=quote(path.relative_to(r).as_posix()),thumb=thumb.relative_to(r).as_posix()))
 payload=json.dumps(batch,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
 html=rd(here/'template.html').replace('__DATA__',payload).replace('__APP__',rd(here/'style.js'))
 put(r/'Review.html',html)
 compare(batch)
 n=len(selected)
 canvas=Image.new('RGB',(1240,108+395*((n+2)//3)),'#f4f6f2');g=ImageDraw.Draw(canvas)
 txt(g,(24,15),'Single-leaf style review',32)
 txt(g,(24,61),'Whole frames   /   source labels unverified   /   no training approvals',19)
 for j,q in enumerate(batch['photos']):
  x=23+401*(j%3);y=100+395*(j//3)
  g.rounded_rectangle((x,y,x+389,y+380),10,fill='white',outline='#d3dfd5')
  with Image.open(r/q['thumb']) as im:
   im.thumbnail((370,320));canvas.paste(im,(x+194-im.width//2,y+168-im.height//2))
  txt(g,(x+12,y+339),q['id'],21)
 canvas.save(r/'Overview.jpg',quality=92)
 name='Single_leaf_style_'+batch['hash'][:10]+'.json'
 content=f"""# Single-leaf style review

[Compare {n} photos with the training set](Review.html) · [Overview](Overview.jpg) · [Source records and hashes](Style_manifest.csv) · [Visual checks](Style_checks.csv)

These are Huy Minh Do’s [Rice Diseases Image Dataset v1](https://www.kaggle.com/datasets/minhhuy2810/rice-diseases-image-dataset/versions/1) release files, labelled Healthy by the source. The 14 examined photos each show one blade against pale paper. N0003 was left out for softer detail. The photos were processed before publication. The gallery displays unchanged source files, with no crops from the previous queue.\n\nLook for one clear focal rice blade, both margins visible over most of its length and enough detail to see leaf texture. The comparison uses the full source frame. Select the training reference on the right or open either photograph for closer inspection.

**Style match**, **Mismatch** and **Unsure** record framing only. **Reset** returns the current photo to Pending. None of these decisions approve a training image, verify leaf health or create a leaf mask. No model was changed.

Use **Export JSON → Download JSON** to keep `{name}`. The backup includes every photo, including pending decisions. If downloads are blocked, use the manual backup. Local autosave depends on the browser. **Import JSON** accepts this batch only.

"""
 if n>=3:content=content.replace('[Overview]','[Direct comparison](Comparison.jpg) · [Overview]')
 put(r/'README.md',content+details)
 print('Built',n,'photos',name,Counter(q['source'] for q in selected))
if __name__=='__main__':assemble()
