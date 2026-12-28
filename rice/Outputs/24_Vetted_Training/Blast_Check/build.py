"""Rebuild the review queue from scored candidates and frozen screen triggers only."""
from pathlib import Path
import os, sys, csv, json, hashlib, re
from html import escape
from urllib.parse import quote
here = Path(__file__).resolve().parent
root, out, project = here.parents[:3]
base = project / 'RicePilot/Training'
sys.path[:0] = [str(x) for x in (root/'Training', out/'21_Joint_Challenge/Benchmark', base, base/'.deps', out/'06_Code', out/'09_Reviewed/Code')]
sys.dont_write_bytecode = True
os.environ.update(HF_HUB_OFFLINE='1', OPENBLAS_NUM_THREADS='1')
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from verifier import proposals, read, save, sha
import control21 as old
s = old.s
candidates = dict(Training='Training', Conservative='Training/Conservative', Edge='Edge',
                  Shape='Shape', Context='Context', Safe='Safe', Global='Global', Deep='Deep')

def queue():
    base_path = old.dest/'controls.csv'
    assert sha(base_path) == old.jsonfile(old.dest/'control.json')['identities']
    controls = {r['id']: r for r in read(base_path) if r['group']=='screen' and r['label']=='Blast'}
    assert len(controls)==474 and sum(int(r['flag']) for r in controls.values())==451
    lost = {}
    for model, folder in candidates.items():
        path = root/folder/'photos.csv'
        if not path.exists() and model in ('Global','Deep'):
            print('Pending', model)
            continue
        digest = path.with_name('scored.json')
        if digest.exists():
            assert sha(path)==old.jsonfile(digest)['sha256']['photos.csv']
        data = [r for r in read(path) if r['group']=='screen' and r['label']=='Blast']
        assert len(data)==474 and {r['id'] for r in data}==controls.keys()
        assert all(r['joint_veto']==controls[r['id']]['flag'] and r['vetted'] in ('0',r['joint_veto']) for r in data)
        lost[model] = {r['id'] for r in data if r['joint_veto']=='1' and r['vetted']=='0'}
        print(model,len(lost[model]))
    ids = set.union(*lost.values())
    assert ids.isdisjoint(r['image_id'] for r in read(root/'Reannotation/photos.csv'))
    result = []
    for uid in ids:
        assert re.fullmatch(r'Rifat\d+',uid)
        counts = {k:int(uid in v) for k,v in lost.items()}
        methods = sum(counts.values()) - min(counts['Training'],counts['Conservative'])
        result.append(dict(image_id=uid,methods=methods,dropped_by='|'.join(k for k in lost if counts[k]),
                           **{'lost_'+k:v for k,v in counts.items()}))
    result.sort(key=lambda r:(-r['methods'],r['image_id']))
    return result, controls, list(lost)

def save_mask(m, path):
    Image.fromarray(m.astype('uint8')*255).save(here/path)
    with Image.open(here/path) as check:
        assert np.array_equal(np.asarray(check)>127,m)

def extract(photos, controls):
    for sub in ('Clean','Marked','Masks','Overview'):
        (here/sub).mkdir(exist_ok=True)
    old.lock_inputs()
    ids,a,c,_ = s.openmaps('screen')
    records, load = s.data('screen')
    assert ids==[r['id'] for r in records]
    fusion,_ = s.runner()
    regions = []
    for no,r in enumerate(photos,1):
        uid = r['image_id']
        j = ids.index(uid)
        im = load(records[j])
        assert s.digest(im)==controls[uid]['rgb_sha']
        raw = fusion.candidate.filtered(a[j],c[j],im,128)[0]
        assert s.flag(raw)==1 and fusion.screen_flags(im,a[j],c[j])['joint'] and not old.ref.gate(im,a[j],c[j])
        parts = proposals(raw)
        assert parts
        src = out/'02_Sources/JournalData'/records[j]['path']
        original = Path(os.path.relpath(src,here)).as_posix()
        w,h = im.size
        r.update(rank=no,source_label='Blast',joint_veto=1,regions=len(parts),original=original,
                 trigger=f'Masks/{uid}.png',overview=f'Overview/{uid}.png',start='Review.html#'+uid,
                 width=w,height=h,image_sha256=sha(src),photo_review='')
        union = np.logical_or.reduce(parts)
        save_mask(union,r['trigger'])
        full = im.copy()
        full.thumbnail((1400,1400),Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(full)
        for index,mask in enumerate(parts,1):
            rid = f'{uid}-R{index:02}'
            y,x = np.nonzero(mask)
            x0,x1,y0,y1 = int(x.min())*w//128,((int(x.max())+1)*w+127)//128,int(y.min())*h//128,((int(y.max())+1)*h+127)//128
            size = max(96,round(max(w,h)*.24),round(max(x1-x0,y1-y0)*2.35))
            cw,ch = min(size,w),min(size,h)
            l,t = max(0,min(w-cw,(x0+x1-cw)//2)), max(0,min(h-ch,(y0+y1-ch)//2))
            box = (l,t,l+cw,t+ch)
            crop = im.crop(box)
            scale = 600/max(crop.size)
            dims = (round(cw*scale),round(ch*scale))
            detail = crop.resize(dims,Image.Resampling.LANCZOS)
            support = np.asarray(Image.fromarray(mask).resize(dims,Image.Resampling.NEAREST,
                         box=(128*l/w,128*t/h,128*(l+cw)/w,128*(t+ch)/h)))
            assert support.any()
            marked = np.asarray(detail).copy()
            for radius,col in [(5,(255,255,255)),(3,(184,0,77))]:
                rim = ndimage.binary_dilation(support,iterations=radius) & ~support
                marked[rim] = col
            marked[support & ~ndimage.binary_erosion(support)] = (184,0,77)
            rec = dict(image_id=uid,region_id=rid,methods=r['methods'],dropped_by=r['dropped_by'],original=original,
                       overview=r['overview'],clean=f'Clean/{rid}.png',marked=f'Marked/{rid}.png',
                       mask=f'Masks/{rid}.png',area_128=int(mask.sum()),x0=x0,y0=y0,x1=x1,y1=y1,
                       crop_left=l,crop_top=t,crop_right=l+cw,crop_bottom=t+ch,start='Review.html#'+rid,region_review='')
            save_mask(mask,rec['mask'])
            detail.save(here/rec['clean'])
            Image.fromarray(marked).save(here/rec['marked'])
            regions.append(rec)
            fx,fy = full.width/w,full.height/h
            rect = (x0*fx,y0*fy,x1*fx,y1*fy)
            draw.rectangle(rect,outline='#172520',width=5)
            draw.rectangle(rect,outline='#ffdc53',width=3)
            pad = max(14,round(full.width/40))
            px = max(0,min(full.width-2*pad,int(x0*fx)))
            py = int(y0*fy)-pad-5 if y0*fy>pad+5 else min(int(y1*fy)+2,full.height-pad-3)
            draw.text((px,py),f'R{index:02}',fill='#ffdc53',font_size=pad,stroke_width=2,stroke_fill='#172520')
        full.save(here/r['overview'])
    return regions

def figure(path, title, name):
    url = quote(path)
    return f'<figure><a href="{url}" target="_blank"><img src="{url}" alt="{name} {title}" loading="lazy">{title}</a></figure>'

def choices(key, prompt, labels):
    items = ''.join(f'<option value="{v}">{txt}</option>' for v,txt in zip(('yes','no','uncertain'),labels))
    return f'<label>{prompt} <select id="v-{key}"><option value="">Unreviewed</option>{items}</select></label>'

def render(photos,regions,models):
    shared = sum(r['methods']>1 for r in photos)
    cards = []
    for p in photos:
        uid = p['image_id']
        links = f'<a href="{quote(p["original"])}" target="_blank">Source file</a> · <a href="{p["trigger"]}" target="_blank">All triggers</a>'
        cards.append(f'''<article id="{uid}">
<h2>{p["rank"]:02} &nbsp; {uid} <small>{p["methods"]} method{"s" if p["methods"]>1 else ""}</small></h2>
<div class="photo">{figure(p["original"],"Original photo",uid)}{figure(p["overview"],"Old trigger locations",uid)}
<div><p>Alert removed by <b>{p["dropped_by"].replace("|",", ")}</b></p>
{choices(uid,"Visible lesion anywhere in this photo",["Yes","No","Unclear"])}
<p>{links}</p></div></div>''')
        for reg in regions:
            if reg['image_id']!=uid:continue
            rid = reg['region_id']
            cards.append(f'''<section id="{rid}">{figure(reg["clean"],"Clean close-up",rid)}{figure(reg["marked"],"Old trigger outline",rid)}
<div><h3>{rid}</h3>{choices(rid,"Outlined trigger overlaps a visible lesion",["Yes","No","Unclear"])}
<p><a target="_blank" href="{reg["mask"]}">Region mask</a> · {reg["area_128"]} cells</p></div></section>''')
        cards.append('<a href="#top">Back to list</a></article>')
    nav = ' '.join(f'<a href="#{p["image_id"]}">{p["image_id"]}</a>' for p in photos)
    page = (here/'gallery.template').read_text(encoding='utf8')
    for key,value in dict(n=len(photos),r=len(regions),shared=shared,models=', '.join(models),
                          cards='\n'.join(cards),links=nav).items():
        page = page.replace('{{'+key+'}}',str(value))
    (here/'Review.html').write_text(page,encoding='utf8')
    for link in re.findall(r'(?:src|href)="([^"]+)"',page):
        from urllib.parse import unquote
        if link.startswith('#'):
            assert f'id="{link[1:]}"' in page
        else:
            assert (here/unquote(link)).is_file(),link
    assert page.count('<select ')==len(photos)+len(regions)
    print(len(photos),'photos,',len(regions),'regions,',shared,'shared losses')
    for p in photos:print(p['image_id'],p['methods'],p['regions'],p['dropped_by'])

if __name__=='__main__':
    photos, controls, models = queue()
    regions = extract(photos,controls)
    save(here/'photos.csv',photos)
    save(here/'regions.csv',regions)
    render(photos,regions,models)

