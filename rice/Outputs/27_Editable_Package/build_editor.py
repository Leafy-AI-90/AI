"""Build the offline v2 editor with Python 3.9+ and the standard library."""
import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / '27_Editable_Review'
ORIGINAL = HERE.parent / '25_Draft_Review' / 'Review.html'
PHOTOS = HERE.parent / '02_Sources' / 'JournalData' / 'Rifat'
TARGET = Path.home() / 'Downloads' / 'Leafy_Annotation_Editor_v2.zip'
RECEIPT = HERE / (TARGET.name + '.sha256')
DATASET = '2d93357ee4f13b63f3b0efe41f04e1eab67dc8eb186c29da70752fc3403e1c6a'
FORMATS = {b'\xff\xd8\xff': 'jpeg', b'\x89PNG\r\n\x1a\n': 'png'}
FOOTER = """<footer>Export backup saves both tabs, saved outlines and notes.
Return only the latest JSON file. Nothing is sent automatically.<br>
Original photos by Shakhawath Hossain Rifat, Tanvir Almas Layes, Afif Hasan and Mayen Uddin Mojumdar.
<a href="https://data.mendeley.com/datasets/vwv3nry3wr/1" target="_blank" rel="noreferrer">Mendeley Data</a> ·
<a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">CC BY 4.0</a>.
Photos unchanged. Leafy outlines are separate.</footer>"""


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def read_const(page, name):
    start = 'const ' + name + '='
    check(page.count(start) == 1, name)
    return json.loads(page.split(start, 1)[1].split(';\n', 1)[0])


def originals(data):
    check(data == read_const(ORIGINAL.read_text(encoding='utf-8'), 'data'), 'Changed case data')
    cases = data['cases']
    canonical = json.dumps(cases, separators=(',', ':'), sort_keys=True, allow_nan=False)
    check(data['dataset'] == DATASET == digest(canonical.encode()), 'Different draft version')
    check(len(cases) == 107 and len({c['id'] for c in cases}) == 107, 'Case count')
    check(sum(len(c['draft']['polygons']) for c in cases) == 133, 'Draft outline count')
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
    return photos


def build():
    page = (SOURCE / 'Review.html').read_text(encoding='utf-8')
    check('leafy-outline-review/v2' in page and 'edited_polygons' in page, 'Missing v2 editor')
    data = read_const(page, 'data')
    photos = originals(data)
    edits = [
        ("img-src 'self' file:", "img-src data:"),
        ("storageKey=schema+'/'+data.dataset", "storageKey=schema+'/portable/'+data.dataset"),
        ('img.src=c.original;', 'img.src=photos[c.image_sha256];'),
        ('<title>Leafy · Outline review</title>', '<title>Leafy · Outline editor v2</title>'),
        ('Leafy &nbsp;·&nbsp; Outline review</div>', 'Leafy &nbsp;·&nbsp; Outline editor v2</div>'),
        ('<button id="export">', '<button class="primary" id="export">'),
        ('<span id="saved"></span>',
         '<div><strong>Export before closing. Return only the JSON file.</strong>'
         '<br><span id="saved"></span> · Resume with Import backup</div>'),
        ('Saved in this browser', 'Saved in this browser only'),
        ('Autosave unavailable · Export a backup', 'Browser save unavailable · Export a backup'),
        ('a.click();unexported=false;setTimeout(', """a.click();unexported=false;
 $('notice').textContent='Check your downloads for '+a.download+'. Return only the latest JSON file.';
 setTimeout("""),
        ('Original unavailable or dimensions changed. Keep this page in its project folder.',
         'Photo failed to load. Export your work, then extract the ZIP again.'),
    ]
    for old, new in edits:
        check(page.count(old) == 1, old)
        page = page.replace(old, new)
    check(page.count('<footer>') == page.count('</footer>') == 1, 'Footer')
    page = page[:page.index('<footer>')] + FOOTER + page[page.index('</footer>')+9:]
    page = page.replace('const data=', 'const photos=' + json.dumps(photos, separators=(',', ':')) + ';\nconst data=')
    guide = (HERE / 'START_HERE.txt').read_text(encoding='utf-8').replace('\n', '\r\n')
    return data, {'START_HERE.txt': guide.encode(), 'Review.html': page.encode()}


def verify(archive, files, data):
    with ZipFile(archive) as z:
        check(z.namelist() == list(files) and z.testzip() is None, 'ZIP entries or CRC')
        for name, expected in files.items():
            raw = z.read(name)
            check(raw == expected, name)
            print(name, len(raw), digest(raw))
        html = z.read('Review.html').decode()
        check(read_const(html, 'data') == data, 'Embedded dataset')
        photos = read_const(html, 'photos')
        check(set(photos) == {c['image_sha256'] for c in data['cases']}, 'Embedded photo keys')
        check("img-src data:;" in html and "img.src=photos[c.image_sha256];" in html, 'Offline images')
        for key, url in photos.items():
            header, payload = url.split(',', 1)
            image = base64.b64decode(payload, validate=True)
            check(digest(image) == key and any(image.startswith(sig) and header == f'data:image/{fmt};base64'
                                              for sig, fmt in FORMATS.items()), key)
    print('Dataset', DATASET)
    print(len(photos), 'images,', len(data['cases']), 'cases')


def main():
    data, files = build()
    staging = BytesIO()
    with ZipFile(staging, 'w') as z:
        for name, raw in files.items():
            z.writestr(ZipInfo(name), raw, compress_type=ZIP_DEFLATED)
    bundle = staging.getvalue()
    fingerprint = digest(bundle)
    if TARGET.exists():
        previous = digest(TARGET.read_bytes())
        check(previous == fingerprint or (RECEIPT.exists() and RECEIPT.read_text().strip() == previous),
              'Refusing to overwrite a different ZIP')
        if previous != fingerprint:
            updated = HERE / (TARGET.name + '.tmp')
            updated.write_bytes(bundle)
            updated.replace(TARGET)
    else:
        with TARGET.open('xb') as out:
            out.write(bundle)
    check(digest(TARGET.read_bytes()) == fingerprint, 'ZIP digest')
    verify(TARGET, files, data)
    (HERE / 'Review.html').write_bytes(files['Review.html'])
    RECEIPT.write_text(fingerprint + '\n', encoding='ascii')
    print(TARGET, len(bundle), fingerprint)


if __name__ == '__main__':
    main()
