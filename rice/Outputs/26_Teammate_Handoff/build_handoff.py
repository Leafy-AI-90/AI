"""Build a portable copy of the verified draft review. Python 3.9+, stdlib only."""
import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / '25_Draft_Review'
PHOTOS = HERE.parent / '02_Sources' / 'JournalData' / 'Rifat'
DOWNLOADS = Path.home() / 'Downloads'
DATASET = '2d93357ee4f13b63f3b0efe41f04e1eab67dc8eb186c29da70752fc3403e1c6a'
FORMATS = {b'\xff\xd8\xff': 'jpeg', b'\x89PNG\r\n\x1a\n': 'png'}

GUIDE = """Leafy | Rice leaf outline review

1. Extract the ZIP. Open Review.html in Chrome, Edge or Firefox on a computer.
   All 85 photos are included. You can work offline.

2. Check both tabs (92 regions and 15 blast photos). Inspect the full photo
   and zoom into the marks. Toggle Draft outline (cyan) and Old alert (orange)
   separately. Judge the visible boundaries. You do not need to diagnose disease.

3. One decision covers every mark in the case. Use Accept outline(s) if the
   edges fit. Describe corrections in Notes before choosing Needs changes.
   Use Needs tracing for a missing outline, No lesion for an unrelated feature
   or Unsure for ambiguity. Auto-advance moves to the next pending case.
   You can leave cases pending. Old alert ratings on the blast tab are optional.

4. Click Export backup before closing. Check that Leafy_review_*.json downloaded.
   Both tabs and all notes are in that file. Review.html stays unchanged.
   Browser storage may be unavailable. Use Import backup with the latest JSON
   to resume. Import replaces both tabs.

5. Send only the latest exported JSON file back to the person who sent the ZIP.
   Nothing is submitted automatically.

Original photos by Shakhawath Hossain Rifat, Tanvir Almas Layes, Afif Hasan
and Mayen Uddin Mojumdar. Unchanged photos with separate Leafy overlays.
https://data.mendeley.com/datasets/vwv3nry3wr/1
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
"""


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def read_const(page, name):
    start = 'const ' + name + '='
    check(page.count(start) == 1, name)
    return json.loads(page.split(start, 1)[1].split(';\n', 1)[0])


def build():
    page = (SOURCE / 'Review.html').read_text(encoding='utf-8')
    data = read_const(page, 'data')
    cases = data['cases']
    canonical = json.dumps(cases, separators=(',', ':'), sort_keys=True, allow_nan=False)
    check(data['dataset'] == DATASET == digest(canonical.encode()), 'Different draft version')
    check(len(cases) == 107 and len({c['id'] for c in cases}) == 107, 'Case count')
    photos = {}
    for case in cases:
        path = (SOURCE / case['original']).resolve()
        check(path.is_relative_to(PHOTOS.resolve()) and path.suffix.lower() == '.jpg', path)
        key = case['image_sha256']
        raw = path.read_bytes()
        fmt = next((kind for signature, kind in FORMATS.items() if raw.startswith(signature)), None)
        check(digest(raw) == key and fmt, path)
        if key not in photos:
            photos[key] = f'data:image/{fmt};base64,' + base64.b64encode(raw).decode('ascii')
    check(len(photos) == 85, 'Photo count')

    edits = [
        ("img-src 'self' file:", "img-src data:"),
        ("storageKey=schema+'/'+data.dataset", "storageKey=schema+'/portable/'+data.dataset"),
        ('img.src=c.original;', 'img.src=photos[c.image_sha256];'),
        ('Original unavailable or dimensions changed. Keep this page in its project folder.',
         'Photo failed to load. Export any work, then extract the ZIP again.'),
        ('<button id="export">', '<button class="primary" id="export">'),
        ('<span id="saved"></span>',
         '<div><strong>Export before closing. Return only the JSON file.</strong>'
         '<br><span id="saved"></span> · Resume with Import backup</div>'),
        ('Saved in this browser', 'Saved in this browser only'),
        ('Autosave unavailable · Export a backup', 'Browser save unavailable'),
        ("$('progress').textContent=done+' of '+list.length+' reviewed';",
         """const count=g=>groups[g].filter(c=>answers[c.id].decision).length;
 $('regions').textContent='Regions '+count('regions')+'/'+groups.regions.length;
 $('blast').textContent='Blast photos '+count('blast')+'/'+groups.blast.length;
 $('progress').textContent=(count('regions')+count('blast'))+' of '+data.cases.length+' reviewed';"""),
        ('a.click();setTimeout(', """a.click();
 $('notice').textContent='Check your downloads for '+a.download+'. Send the latest JSON file back to the sender.';
 setTimeout("""),
        ('Name any mark to change, e.g. P02 extends too far.', 'Name the marks and describe the corrections.'),
        ('<footer>Review only. Training stays paused. Export one JSON backup for both tabs before moving files or switching browsers.</footer>',
         '<footer>Export backup saves both tabs and notes. Review.html stays unchanged. '
         'Nothing is sent automatically.<br>Original photos by Shakhawath Hossain Rifat, Tanvir Almas Layes, '
         'Afif Hasan and Mayen Uddin Mojumdar. '
         '<a href="https://data.mendeley.com/datasets/vwv3nry3wr/1" target="_blank" rel="noreferrer">Mendeley Data</a> · '
         '<a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">CC BY 4.0</a>. '
         'Leafy overlays are separate.</footer>'),
    ]
    for old, new in edits:
        check(page.count(old) == 1, old)
        page = page.replace(old, new)
    anchor = "const $=id=>document.getElementById(id);"
    check(page.count(anchor) == 1, 'Page structure')
    page = page.replace(anchor, 'const photos=' + json.dumps(photos, separators=(',', ':')) + ';\n' + anchor)
    return data, {'START_HERE.txt': GUIDE.replace('\n', '\r\n').encode(), 'Review.html': page.encode()}


def verify(archive, files, data):
    with ZipFile(archive) as z:
        check(z.namelist() == list(files), 'ZIP entries')
        for name, expected in files.items():
            raw = z.read(name)
            check(raw == expected, name)
            print(name, len(raw), digest(raw))
        html = z.read('Review.html').decode()
        check(read_const(html, 'data') == data, 'Embedded dataset')
        photos = read_const(html, 'photos')
        check(set(photos) == {c['image_sha256'] for c in data['cases']}, 'Embedded photo keys')
        for key, url in photos.items():
            header, payload = url.split(',', 1)
            image = base64.b64decode(payload, validate=True)
            check(digest(image) == key and any(image.startswith(sig) and header == f'data:image/{fmt};base64'
                                              for sig, fmt in FORMATS.items()), key)
    print('Dataset', DATASET)
    print(archive, archive.stat().st_size, digest(archive.read_bytes()))


def main():
    data, files = build()
    for name, raw in files.items():
        (HERE / name).write_bytes(raw)
    staging = BytesIO()
    with ZipFile(staging, 'w') as z:
        for name, raw in files.items():
            z.writestr(ZipInfo(name), raw, compress_type=ZIP_DEFLATED)
    bundle = staging.getvalue()
    index = 1
    while True:
        suffix = '' if index == 1 else f'_{index}'
        target = DOWNLOADS / f'Leafy_Annotation_Review{suffix}.zip'
        if not target.exists():
            with target.open('xb') as out:
                out.write(bundle)
            break
        if target.is_file() and digest(target.read_bytes()) == digest(bundle):
            break
        index += 1
    verify(target, files, data)



if __name__ == '__main__':
    main()
