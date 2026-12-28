"""Rebuild this offline comparison from the recorded training inputs using Pillow."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageChops, ImageFont, ImageFilter
from urllib.parse import quote
from html import escape
import ast, csv, hashlib, json

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
RUN = '09_Reviewed/Training/res512'
NN = Image.Resampling.NEAREST
PINK = '#ff2874'
CYAN = '#00eaff'
# EXIF-unchanged training coordinates, right and bottom bounds excluded.
# Text describes the visible pair only. It never enters the target rasters.
CASES = [
    ('Rifat0318', (1007, 1411, 1295, 1579), 'Small round spot',
     'The small brown ring and its centre are marked together. The patch above and to the left shows continuous green lines.'),
    ('Rifat0259', (2533, 1963, 2929, 2194), 'Narrow streak between veins',
     'The dark mark tapers at both ends. The parallel lines in the upper right continue across the clear patch.'),
    ('Hasan0250', (58, 210, 190, 287), 'Pale patch at the leaf edge',
     'The pale patch on the right reaches the leaf edge. The yellow-green strip on the left was marked clear.'),
    ('Hasan0037', (29, 231, 197, 329), 'Pointed oval with a pale centre',
     'The outline includes the centre and brown rim. The green strip on the left is clear. The surrounding yellow area has no label.'),
    ('Rifat0457', (424, 835, 652, 968), 'Dark rim near the background',
     'The oval has a pale interior and a dark border. Only the green patch below and to the left is marked clear. The white background has no label.'),
    ('Hasan0285', (51, 127, 291, 267), 'Long brown patch',
     'The marked area extends along the lower side of the blade. A narrow strip above it was marked clear.'),
]

def rows(name):
    with (OUT / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def index(name):
    return {r['id']: r for r in rows(name)}

def sha(path):
    return hashlib.sha256((OUT / path).read_bytes()).hexdigest()

def checked(path, digest, mode='L'):
    assert sha(path) == digest, path
    with Image.open(OUT / path) as im:
        return im.convert(mode)

approved = index('09_Reviewed/approved.csv')
saved = index('10_Round2/approved.csv')
previous = index('04_Models/all95/additional.csv')
offsets = index('03_Annotations/Rifat/manifest.csv')
trained = index(RUN + '/training.csv')
visits = rows(RUN + '/exposures.csv')
locked = json.loads((OUT / RUN / 'locked.json').read_text())
assert locked['epoch'] == 3 and locked['side'] == 512
assert sha('09_Reviewed/approved.csv') == json.loads((OUT / RUN / 'settings.json').read_text())['source_sha']

def inputs(uid):
    r, t, s, p = approved[uid], trained[uid], saved[uid], previous[uid]
    assert r['decision'] == 'accept' and r['approved_v1'] == '1' and s['approval'] == 'round1_accept'
    assert t['kind'] == 'approved' and p['status'] == 'fit'
    assert t['sha'] == r['image_sha256'] == s['image_sha256'] == p['hash']
    assert s['mask_sha256'] == r['mask_sha256']
    steps = [(int(v['epoch']), int(v['step'])) for v in visits if v['id'] == uid and int(v['epoch']) <= locked['epoch']]
    assert [ep for ep, _ in steps] == [1, 2, 3]
    photo = checked(r['photo'], r['image_sha256'], 'RGB')
    mark = checked(r['mask'], r['mask_sha256'])
    clear = checked(s['clear'], s['clear_sha256'])
    # Match extra() in 09_Reviewed/Training/reviewed.py before relying on the saved clear PNG.
    old = checked(p['mark'], p['mask_sha']).point(lambda a: 255 if a > 127 else 0)
    valid = checked(p['valid_or_ignore'], p['scope_sha']).point(lambda a: 255 if a > 127 else 0)
    if int(p['invert']):
        valid = ImageChops.invert(valid)
    rebuilt = ImageChops.subtract(valid, old)
    if p['source'] == 'Rifat':
        plane = Image.new('L', (1000, 1000))
        plane.paste(rebuilt, ast.literal_eval(offsets[uid]['crop_xy']))
        rebuilt = plane.resize(photo.size, NN)
    assert photo.size == mark.size == clear.size == rebuilt.size
    assert not ImageChops.difference(rebuilt, clear).getbbox()
    assert not ImageChops.multiply(mark, clear).getbbox()
    for mask, col in ((mark, 'mark_pixels'), (clear, 'clear_pixels')):
        assert sum(mask.histogram()[1:255]) == 0
        assert mask.resize((512,512), NN).histogram()[255] == int(t[col]) > 0
    proof = dict(id=uid, photo=r['photo'], lesion=r['mask'], clear=s['clear'],
                 image_sha256=r['image_sha256'], lesion_sha256=r['mask_sha256'], clear_sha256=s['clear_sha256'],
                 approval='09_Reviewed/approved.csv', clear_index='10_Round2/approved.csv',
                 training=RUN + '/training.csv', locked=RUN + '/locked.json', exposure_log=RUN + '/exposures.csv',
                 epochs_steps=' '.join(f'{ep}/{step}' for ep, step in steps),
                 lesion_pixels_512=t['mark_pixels'], clear_pixels_512=t['clear_pixels'])
    return photo, mark, clear, proof

def pair(uid, box):
    photo, mark, clear, proof = inputs(uid)
    a, b, c, d = box
    assert 0 <= a < c <= photo.width and 0 <= b < d <= photo.height
    assert (c-a)*7 == (d-b)*12
    proof.update(left=a, top=b, right_exclusive=c, bottom_exclusive=d)
    raw = photo.crop(box).resize((720,420), Image.Resampling.LANCZOS)
    labelled = raw.copy()
    for mask, color in [(mark, PINK), (clear, CYAN)]:
        assert mask.histogram()[255] == mask.crop(box).histogram()[255]
        field = mask.crop(box).resize(raw.size, NN)
        # A subtle fill covers just labelled pixels. Trace outside the boundary to preserve detail.
        labelled.paste(color, (0,0,*raw.size), field.point(lambda v: v//9))
        for width, ink in [(7, '#173931'), (5, color)]:
            stroke = ImageChops.subtract(field.filter(ImageFilter.MaxFilter(width*2+1)), field)
            labelled.paste(ink, (0,0,*raw.size), stroke)
    raw.save(HERE / 'Pairs' / (uid + '.png'))
    labelled.save(HERE / 'Pairs' / (uid + '_labels.png'))
    return raw, labelled, proof

def chart(pairs):
    paper = Image.new('RGB',(1040,1254),'#f7f9f5')
    draw = ImageDraw.Draw(paper)
    ink, muted = '#133a30', '#47675b'
    def label(x, y, text, size, weight='', color=ink, anchor='lm'):
        font = ImageFont.truetype('C:/Windows/Fonts/segoeui'+weight+'.ttf', size)
        draw.text((x,y), text, font=font, fill=color, anchor=anchor)
    label(32, 43, 'Lesion and clear tissue', 47, 'b')
    label(1008, 46, 'RICE  /  TRAINING LABELS', 23, 'b', muted, 'rm')
    draw.ellipse((34,91,62,119),outline='#ed1762',width=6)
    label(75,103,'Lesion',31,'b')
    draw.rectangle((232,91,264,119),outline='#009ab8',width=6)
    label(278,103,'No lesion',31,'b')
    label(1008,103,'Unmarked areas have no label',30,'', muted, 'rm')
    draw.line((32,145,1008,145),fill='#b8ccc2',width=2)
    label(32,175,'Original crop',29,'b')
    label(528,175,'Training labels',29,'b')
    for n,(raw, labelled, _) in enumerate(pairs[:3]):
        uid,_,title,_ = CASES[n]
        y = 205+n*350
        for x, im in [(32,raw),(528,labelled)]:
            paper.paste(im.resize((480,280), Image.Resampling.LANCZOS), (x,y))
        label(32,y+308,title,31,'b')
        label(1008,y+308,uid,26,'',muted,'rm')
    paper.save(HERE / 'Training.png')

def card(i, proof):
    uid, _, title, text = CASES[i]
    links = ' '.join(f'<a href="../{quote(proof[field])}">{name}</a>' for field, name in
                     [('photo','Full photo'),('lesion','Lesion mask'),('clear','Clear mask')])
    return f"""<article id="{uid}">
      <header><h2>{escape(title)}</h2><small>{uid}</small></header>
      <div class="pair">
        <figure><figcaption>Original crop</figcaption><a href="Pairs/{uid}.png"><img src="Pairs/{uid}.png" width="720" height="420" alt="{escape(title)} on a rice leaf"></a></figure>
        <figure><figcaption>Training labels</figcaption><a href="Pairs/{uid}_labels.png"><img src="Pairs/{uid}_labels.png" width="720" height="420" alt="{escape(text)}"></a></figure>
      </div>
      <p>{escape(text)}</p>
      <nav>{links}</nav>
    </article>"""

if __name__ == '__main__':
    (HERE / 'Pairs').mkdir(exist_ok=True)
    pairs = [pair(uid,box) for uid,box,_,_ in CASES]
    chart(pairs)
    with (HERE / 'manifest.csv').open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(pairs[0][2]))
        writer.writeheader()
        writer.writerows(proof for _,_,proof in pairs)
    cards = '\n'.join(card(i, p[2]) for i,p in enumerate(pairs))
    template = (HERE / 'guide_template.html').read_text(encoding='utf-8')
    (HERE / 'Guide.html').write_text(template.replace('<!--PAIRS-->',cards), encoding='utf-8')
    print('Checked training IDs and rebuilt clear masks:', ', '.join(p[2]['id'] for p in pairs))

