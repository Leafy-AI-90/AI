import csv
import hashlib
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageOps
from route import use

BASE = Path(__file__).resolve().parents[2]
AUDIT = BASE / '19_Single_Leaf' / 'Audit'
DATA = BASE / '20_Multileaf' / 'Data'
ROSTER = BASE / '17_Multiscale' / 'Training' / 'logs' / 'roster.csv'


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def check(item):
    dataset, kind, comp, path = item
    with Image.open(path) as im:
        decision = use(ImageOps.exif_transpose(im).convert('RGB'))
    assert type(decision) is bool
    return (dataset, kind, comp, decision)


def main():
    print(hashlib.sha256(Path(__file__).with_name('route.py').read_bytes()).hexdigest())
    roles = {r['id']: r['role'] for r in rows(ROSTER) if r['role'] in {'fit', 'dev'}}
    cases = [(roles[r['id']], r['kind'], r['composition'], AUDIT / r['link'])
             for r in rows(AUDIT / 'composition.csv') if r['id'] in roles]
    # Descriptive activation count only. No individual composition labels.
    cases += [('new/train', 'Healthy label', 'unscored', DATA / r['path'])
              for r in rows(DATA / 'manifest.csv')
              if r['split'] == 'train' and r['label'] == 'healthy']
    with ThreadPoolExecutor(max_workers=4) as pool:
        counts = Counter(pool.map(check, cases))
    for key in sorted(counts):
        print(*key, counts[key])


if __name__ == '__main__':
    main()
