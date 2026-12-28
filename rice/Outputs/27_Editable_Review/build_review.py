"""Build the editable review from the verified v1 dataset. Python 3.9+, stdlib only."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / '25_Draft_Review' / 'Review.html'
DATASET = '2d93357ee4f13b63f3b0efe41f04e1eab67dc8eb186c29da70752fc3403e1c6a'


def check(condition, error):
    if not condition:
        raise ValueError(error)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def build():
    source = BASE.read_text(encoding='utf-8')
    check(source.count('const data=') == 1, 'Missing v1 data')
    payload = source.split('const data=', 1)[1].split(';\n', 1)[0]
    data = json.loads(payload)
    cases = data['cases']
    canonical = json.dumps(cases, separators=(',', ':'), sort_keys=True, allow_nan=False)
    check(DATASET == data['dataset'] == digest(canonical.encode()), 'Draft version mismatch')
    check(len(cases) == len({c['id'] for c in cases}) == 107, 'Case count')
    for case in cases:
        image = (HERE / case['original']).resolve()
        check(image.is_relative_to(HERE.parent.resolve()) and
              digest(image.read_bytes()) == case['image_sha256'], image)
    template = (HERE / 'review.template.html').read_text(encoding='utf-8')
    check(template.count('__DATA__') == 1, 'Template placeholder')
    return template.replace('__DATA__', payload).encode()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check the existing build without writing')
    args = parser.parse_args()
    page = build()
    target = HERE / 'Review.html'
    if args.check:
        check(page == target.read_bytes(), 'Stale editable review')
    else:
        target.write_bytes(page)
    print('Verified 107 cases and source images. Dataset SHA-256', DATASET)
