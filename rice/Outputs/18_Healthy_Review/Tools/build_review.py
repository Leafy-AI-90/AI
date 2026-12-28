"""Offline asset compiler. Originals are read-only. Never reads decisions or runs a model."""
from pathlib import Path
from urllib.parse import quote
import csv,sys,io,re,os,json,hashlib,html
from PIL import Image,ImageOps,ImageDraw,ImageFont
tools=Path(__file__).resolve().parent
root=tools.parent
test='--test' in sys.argv
dest=tools/'QA' if test else root
thumbs=dest/'ReviewAssets'
sheets=dest/'ContactSheets'
for p in [thumbs,sheets]:p.mkdir(parents=True,exist_ok=True)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return path.read_text(encoding='utf-8-sig')
def href(path,d=dest):return quote(os.path.relpath(path,d).replace('\\','/'),safe='/')
def text(path,txt):path.write_text(txt,encoding='utf8')
def loadcsv(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def rows():
 if test:
  for d in ['Journals','Archives']:
   for q in loadcsv(root/d/'candidates.csv')[:8]:
    q['path']=d+'/'+q['path'];path=root/q['path']
    with Image.open(path) as im:q.update(width=im.width,height=im.height,orientation=im.getexif().get(274,1) or 1,sha256=sha(path))
    yield q
 else:yield from loadcsv(root/'manifest.csv')
records=list(rows())
assert records and len({q['id'] for q in records})==len({q['sha256'] for q in records})==len(records)
batch=dict(hash='QA_TEST_ONLY' if test else sha(root/'manifest.csv'),test=test,photos=[])
for j,q in enumerate(records):
 p=(root/q['path']).resolve();assert p.is_relative_to(root) and p.is_file() and q['sha256'].lower()==sha(p),p
 assert q['id'].strip() and q['id'] not in ('constructor','__proto__','prototype')
 if not test:assert q['source'] and q['license'] and q['label']
 t=thumbs/(q['sha256'][:28]+'.jpg')
 display=p
 with Image.open(p) as im:
  assert (im.width,im.height)==(int(q['width']),int(q['height'])) or (im.height,im.width)==(int(q['width']),int(q['height']))
  supported=im.format in ('JPEG','PNG','WEBP','GIF','BMP')
  if not supported or not t.exists():
   if im.format=='JPEG':im.draft('RGB',(660,660))
   thumb=ImageOps.exif_transpose(im).convert('RGB')
   if not supported:
    display=thumbs/(q['sha256'][:28]+'_large.png')
    thumb.save(display)
   thumb.thumbnail((640,640),Image.Resampling.LANCZOS)
   thumb.save(t,format='JPEG',quality=89,optimize=True)
 with Image.open(t) as check:check.verify()
 entry=dict(q,original=href(p),display=href(display),thumb=href(t))
 batch['photos'].append(entry)
 if (j+1)%100==0:print('Verified',j+1,flush=True)
def font(name,size):return ImageFont.truetype(str(Path(os.environ['WINDIR'])/'Fonts'/name),size)
regular=font('segoeui.ttf',20);bold=font('segoeuib.ttf',22);title=font('segoeuib.ttf',31)
pages=[]
for start in range(0,len(records),20):
 items=records[start:start+20]
 canvas=Image.new('RGB',(1560,110+324*((len(items)+3)//4)),'#f5f7f3');g=ImageDraw.Draw(canvas)
 page=start//20+1
 g.text((32,24),'Healthy rice candidates',font=title,fill='#143f31')
 g.text((1520,45),f'{start+1}–{start+len(items)} of {len(records)}    /    Sheet {page:02}',font=regular,fill='#315342',anchor='rm')
 for j,q in enumerate(items):
  x=30+378*(j%4);y=90+324*(j//4)
  g.rounded_rectangle((x,y,x+364,y+310),12,fill='white',outline='#d2ddd3')
  with Image.open(thumbs/(q['sha256'][:28]+'.jpg')) as pic:
   pic.thumbnail((346,257),Image.Resampling.LANCZOS)
   canvas.paste(pic,(x+182-pic.width//2,y+132-pic.height//2))
  g.text((x+12,y+270),q['id'],font=bold,fill='#143f31')
 path=sheets/f'Sheet_{page:02}.jpg';canvas.save(path,quality=92,optimize=True)
 pages.append(f'<section><h2><a href="{path.name}">Sheet {page:02}</a> · {start+1}–{start+len(items)}</h2><img src="{path.name}" alt="Sheet {page}" loading="lazy"><p>'+(' · '.join(f'<a href="../Review.html#id={quote(q["id"])}">{html.escape(q["id"])}</a>' for q in items))+'</p></section>')
text(sheets/'index.html','<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Photo contact sheets</title><style>body{background:#f5f7f3;color:#143f31;font:17px/1.6 Segoe UI,sans-serif;margin:24px auto;max-width:1260px;padding:0 20px}a{color:#115940}img{width:100%}section{border-top:1px solid #ddd}</style><h1>Healthy rice candidates</h1><p>Source labels await review. Select an ID beneath a sheet to inspect the full image in the <a href="../Review.html">review app</a>.</p>'+''.join(pages)+'</html>')
if not test:
 groups={}
 for q in records:groups.setdefault(q["source"],[]).append(q)
 sample=Image.new('RGB',(1260,115+292*len(groups)),'#f4f6f2');g=ImageDraw.Draw(sample)
 g.text((30,18),'Healthy rice photographs',font=title,fill='#163e32')
 g.text((30,62),f'{len(records)} pending review    /    Four examples per source, selected by file order',font=regular,fill='#415e50')
 for j,(source,rr) in enumerate(groups.items()):
  y=104+292*j
  g.text((30,y),source.replace(' | ',' · '),font=bold,fill='#163e32')
  for i in range(4):
   q=rr[round(i*(len(rr)-1)/3)]
   x=30+302*i
   g.rounded_rectangle((x,y+39,x+292,y+273),10,fill='white',outline='#d4e0d6')
   with Image.open(thumbs/(q['sha256'][:28]+'.jpg')) as pic:
    pic.thumbnail((280,186),Image.Resampling.LANCZOS)
    sample.paste(pic,(x+146-pic.width//2,y+136-pic.height//2))
   g.text((x+146,y+233),q['id'],anchor='mt',font=bold,fill='#163e32')
 sample.save(dest/'Overview.jpg',quality=92,optimize=True)
payload=json.dumps(batch,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
app=read(tools/'template.html').replace('__STYLE__',read(tools/'ui.css')).replace('__SCRIPT__',read(tools/'review.js')).replace('__PAYLOAD__',payload)
text(dest/'Review.html',app)
print('Test build' if test else 'Live build',len(records),'photos',len(pages),'sheets',len(app),'characters')
