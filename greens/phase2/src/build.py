"""Validate and assemble the offline draft. Run from greens/phase2."""
from mine import *
from collections import Counter
import base64
sys.path.insert(0,str(Path('../audit/.deps').resolve()))
from shapely.geometry import Polygon,Point
import numpy as np
OUT=Path('review')
def b64(im,side):
    p=im.copy()
    p.thumbnail((side,side),Image.Resampling.LANCZOS)
    b=io.BytesIO()
    p.save(b,format='JPEG',quality=91,subsampling=0)
    return "data:image/jpeg;base64,"+base64.b64encode(b.getvalue()).decode()
def check(l,w,h):
    xy=l['xy']
    assert len(xy)>=3 and len(set(map(tuple,xy)))==len(xy)
    assert all(type(x)==type(y)==int and 0<=x<w and 0<=y<h for x,y in xy+[l["tap"]])
    shape=Polygon(xy)
    assert shape.is_valid and shape.contains(Point(l['tap']))
    mask=Image.new('1',(w,h))
    ImageDraw.Draw(mask).polygon(list(map(tuple,xy)),fill=1)
    assert mask.getpixel(tuple(l['tap']))
    return shape,np.asarray(mask)
def group(r):
    if r['group'] in ('Judgefloro','JFVelasquez Floro'):return 'Philippines · SaySim and related fields'
    return r['group']
def excluded(r):
    k=r['id']
    if r['reason']:return r['reason']
    if k in ['I184446353','W22603098']:return 'Prepared food'
    if k in ['W52638606','W52638610','W98450865','W115875942']:return 'Mixed market produce or distant bundles'
    if k in ['W71984903','W71984908']:return 'Photographer or wide garden view'
    if k in ['W104384950','W104384957']:return 'Partial or redundant wet leaf view'
    if 'field' in r['title'].lower():return 'Wide rows or blades too small for first pass'
    if k in ('W97847359','W97847371'):return 'Similar flower shots · linked pair'
    return 'Flower or canopy view, no priority blade'
def build():
    rows=list(csv.DictReader(open(BASE/'downloads.csv',encoding='utf8')))
    by={r['id']:r for r in rows}
    assert len(rows)==len(by)
    audit=read('dedup.json')
    assert audit['screened']==sum(bool(r['sha']) for r in rows) and not audit['exact'] and not audit['pixels']
    seen={}; items=[]; checks=[]; reviewed=[]; rejected=[]; preview=[]
    for f in sorted(Path('annotations').glob('[A-F].json')):
        for p in json.loads(f.read_text(encoding='utf-8-sig')):
            k=p['id']
            assert k not in seen and k in by
            seen[k]=(f.stem,p)
    held=list(csv.DictReader(open('annotations/holds.csv',encoding='utf-8-sig')))
    original={k+'_'+str(j) for k,(_,p) in seen.items() for j,l in enumerate(p['leaves'],1)}
    skip={r['original'] for r in held}
    assert len(skip)==len(held) and skip<=original and all(r['reference'] in original for r in held)
    for k,(_,p) in seen.items():
        before=p['leaves']
        p['leaves']=[dict(l,original=j) for j,l in enumerate(before,1) if k+'_'+str(j) not in skip]
        if len(before)>len(p['leaves']):
            p['note']=('Possible repeat view. All outlines held.' if not p['leaves'] else 'Some outlines withheld as possible repeats. '+p['note'])
    for r in rows:
        k=r['id'];batch,p=seen.get(k,('',{}))
        reason=('' if p['leaves'] else p['note']) if p else excluded(r)
        status='pending' if not reason else 'reserve' if r['sha'] else 'not fetched'
        reviewed.append(dict(id=k,status=status,batch=batch,leaves=len(p.get('leaves',[])),reason=reason,group=group(r),pilot=r['prior'].strip(),source=r['source'],page=r['page'],credit=r['creator'],license=r['license'],sha256=r['sha']))
        if reason:
            if r['sha']:rejected.append((r,reason))
            continue
        im=ImageOps.exif_transpose(Image.open('photos/'+k+'.jpg')).convert('RGB')
        w,h=Image.open('queue/'+k+'.jpg').size
        assert im.size==(int(r['w']),int(r['h']))
        shapes=[];used=np.zeros((h,w),bool)
        for j,l in enumerate(p['leaves'],1):
            shape,m=check(l,w,h)
            assert all(shape.intersection(a).area==0 for a in shapes) and not (used&m).any(),(k,j)
            shapes.append(shape);used|=m
            assert l['confidence'] in ('high','medium','low') and l['note']
            checks.append(dict(photo=k,leaf=j,original=l["original"],batch=batch,confidence=l['confidence'],points=len(l['xy']),pixels=int(m.sum()),tap_clearance=round(shape.boundary.distance(Point(l['tap'])),2),review='pending'))
        item=dict(id=k,sha=r['sha'],w=w,h=h,native=f"{im.width} × {im.height}",source=r['source'],page=r['page'],title=r['title'],license=r['license'],author=r['creator'],group=group(r),prior=r['prior'].strip(),note=p['note'],leaves=p['leaves'],batch=batch)
        items.append(item)
        preview.append((item,b64(im,1440),b64(im,108)))
    items.sort(key=lambda m:(bool(m['prior']),m['group'],m['id']))
    version=hashlib.sha256(json.dumps(items,sort_keys=True).encode()).hexdigest()[:12]
    data=dict(version=version,photos=items)
    (OUT/'drafts.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    for item,src,thumb in preview:item.update(src=src,thumb=thumb)
    save(OUT/'catalog.csv',reviewed)
    save(OUT/'geometry.csv',checks)
    tmpl=Path("src/review.html").read_text(encoding="utf-8-sig")
    (OUT/'Review.html').write_text(tmpl.replace('__DATA__',json.dumps(data,separators=(',',':')).replace('<',r'\u003c')),encoding='utf8')
    stats=dict(version=version,raw_blades=len(original),withheld=len(held),records=len(rows),downloaded=audit['screened'],reserved=len(rejected),batches=Counter(b for b,p in seen.values()),inspected=len(seen),photos=len(items),leaves=len(checks),new_photos=sum(not m['prior'] for m in items),new_leaves=sum(len(m['leaves']) for m in items if not m['prior']),legacy_validation=sum('validation' in m['prior'] for m in items),groups=len(set(m['group'] for m in items)),confidence=Counter(c['confidence'] for c in checks),licenses=Counter(m['license'] for m in items),min_tap_clearance=min(c['tap_clearance'] for c in checks))
    (OUT/'summary.json').write_text(json.dumps(stats,indent=2))
    print(stats,flush=True)
    index=['<!doctype html><meta charset=utf-8><title>Leafy AI · Screening reserve</title><style>body{font:15px system-ui;color:#173c31;background:#f5f7f3;margin:3vw}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(205px,1fr));gap:14px}article{background:white;border-radius:10px;padding:10px;overflow-wrap:anywhere}img{width:100%;height:165px;object-fit:contain;background:#15392e}a{color:#106a48}small{display:block;color:#576e65}</style><a href="Review.html">Open leaf review</a><h1>Screening reserve</h1><p>These '+str(len(rejected))+' photos are outside the draft. Select a thumbnail to inspect the local source. Credits link to the source page.</p><input type=search placeholder="Filter photos" oninput="for(let a of document.querySelectorAll(\'article\'))a.hidden=!a.textContent.toLowerCase().includes(this.value.toLowerCase())"><p></p><main>']
    for r,reason in sorted(rejected,key=lambda x:(x[1],x[0]['id'])):
        k=r['id']
        index.append(f'<article><a href="../photos/{k}.jpg" target="_blank"><img loading="lazy" alt="{k}" src="../queue/{k}.jpg"></a><b>{k}</b><br>{html.escape(reason)}<small><a href="{html.escape(r["page"])}">{html.escape(r["creator"])}</a> · {html.escape(r["license"])}</small></article>')
    (OUT/'Reserve.html').write_text(''.join(index)+'</main>',encoding='utf8')
if __name__=='__main__':build()
