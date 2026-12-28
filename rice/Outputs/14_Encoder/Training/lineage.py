"""Count distinct healthy views retained by the selected weight lineage."""
from pathlib import Path
from collections import Counter
import json,csv
root=Path(__file__).resolve().parent
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def stats(ft,extra):
    first=root if ft else root/'control'
    second=root/('FTplus' if ft else 'controlplus')
    log=rows(first/'logs/exposures.csv')
    k=json.loads((first/'locked.json').read_text())['epoch']
    full=[r for r in log if r['kind']=='Healthy']
    included=[r for r in full if int(r['epoch'])<=k]
    ids={r['id']:r['pool'] for r in rows(root/'logs/healthy.csv')}
    if extra:
        added=[r for r in rows(second/'logs/exposures.csv') if r['kind']=='Healthy']
        ids={r['id']:r['pool'] for r in rows(second/'logs/healthy.csv')}
        full.extend(added)
        included.extend(added)
    assert len({r['pixel_hash'] for r in full})==len(full)
    pools=Counter(ids[r['id']] for r in included)
    return dict(model=('FT' if ft else 'control')+('plus' if extra else ''),
                original_photos=len(ids),primary_epoch=k,all_views=len(full),retained_views=len(included),
                discarded_views=len(full)-len(included),retained_original=pools['original'],retained_additional=pools['additional'],
                retained_AACS=pools['extra'],blurred_all=sum(int(r['blur']) for r in full),
                blurred_retained=sum(int(r['blur']) for r in included))
if __name__=='__main__':
    data=[stats(ft,extra) for extra in [False,True] for ft in [True,False]]
    with (root/'checks/lineage.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
    print(json.dumps(data,indent=2))
