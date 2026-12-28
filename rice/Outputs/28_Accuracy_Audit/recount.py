"""Recount saved outcomes. No inference, model selection, or training."""
import csv
from collections import Counter, defaultdict
from pathlib import Path

root = Path(__file__).resolve().parents[1]
def read(name):
    with (root / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

screen = read('17_Multiscale/Blind/Benchmark/screen_photos.csv')
v = {r['image_id']:r['verdict'] for r in read('24_Vetted_Training/Decisions/photos.csv')}
regions = read('24_Vetted_Training/Decisions/regions.csv')
print('Screen', Counter(r['label'] for r in screen))
for mode in ('A','current'):
    print(mode, Counter(r['label'] for r in screen if r[mode]=='1'))
print('Blast switches',sum(r['A']!=r['current'] for r in screen if r['label']=='Blast'))
print('Photo verdicts',Counter(v.values()))
print('Region decisions', Counter(r['decision'] for r in regions))
print('Both tagged edge', Counter(r['decision'] for r in regions if r['category']==r['second_category']=='edge'))
by_photo = defaultdict(list)
for r in regions:
    by_photo[r['image_id']].append(r)
print('Exclusively edge',Counter(v[k] for k,rs in by_photo.items()
      if all(r['category']==r['second_category']=='edge' for r in rs)))
area = defaultdict(int)
for r in read('24_Vetted_Training/Regions/regions.csv'):
    if r['group']=='screen':
        area[r['id']] = max(area[r['id']],int(r['area']))
assert set(area)=={r['id'] for r in screen if r['current']=='1'}
assert set(v)=={r['id'] for r in screen if r['current']=='1' and r['label']!='Blast'}
print('Minimum, no-lesion removed, ambiguous removed, blast removed, remaining healthy, remaining blast')
for minimum in (8,9,10,12,16):
    removed = Counter(v.get(i,'blast') for i,a in area.items() if a<minimum)
    negative, blast = removed['approve_fp'],removed['blast']
    uncertain = sum(removed.values())-negative-blast
    print(minimum,negative,uncertain,blast,len(v)-negative-uncertain,len(area)-len(v)-blast)
targets=read('24_Vetted_Training/Training/targets.csv')
for grid in ('128','512'):
    rows=[r for r in targets if r['model']=='joint_veto' and r['grid']==grid]
    for size in ('small','tiny'):
        subset=[r for r in rows if r[size]=='1']
        print(grid,size,'total',len(subset),'matched',sum(int(r['matched']) for r in subset),
              'touched',sum(int(r['touches'])>0 for r in subset))
    print('Tiny per photo',Counter(r['id'] for r in subset))
epochs=read('17_Multiscale/Training/logs/history.csv')
print('Epochs',len(epochs),'loss',epochs[0]['loss'],epochs[-1]['loss'],'tiny hits',Counter(r['tiny'] for r in epochs))

