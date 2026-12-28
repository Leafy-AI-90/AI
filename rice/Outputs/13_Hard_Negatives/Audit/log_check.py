from data_audit import *
import math
train=read(cache/'train.csv')
idx={r['id']:i for i,r in enumerate(train)}
minable={r['id']:int(r['k'])for r in read('minable.csv')}
y=load('targets')
rows=[]
for arm,armroot in [('HN',work),('control',work/'control')]:
 log=armroot/'logs'
 if not (log/'history.csv').exists():continue
 hist=read(log/'history.csv');samples=read(log/'exposures.csv');m=read(log/'mining.csv') if arm=='HN' else []
 for j,r in enumerate(hist,1):
  assert int(r['epoch'])==j
  a=[q for q in samples if int(q['epoch'])==j]
  b=[q for q in m if int(q['epoch'])==j]
  if len(a)!=391 or (arm=='HN' and len(b)!=225):break
  assert {q['id'] for q in a}==set(idx)
  assert {int(q['step']) for q in a}==set(range((j-1)*33+1,j*33+1))
  assert r['hash']==sha(armroot/'epochs'/f'epoch_{j:02d}.safetensors')
  assert math.isfinite(float(r['loss']))
  if arm=='HN':
   assert set(minable)=={q['id']for q in b}
   for q in b:
    i=idx[q['id']]
    assert train[i]['kind']==q['kind'] and int(q['pixel_count'])==minable[q['id']]
    assert q['kind']=='Healthy' or y[i,int(q['peak_y']),int(q['peak_x'])]==1
    assert 0<=float(q['priority'])<=1
  rows.append(dict(arm=arm,epoch=j,exposures=len(a),negative_rows=len(b),top_pixels=sum(int(q['pixel_count'])for q in b),dev_regions_lost=r['lost_regions'],dev_photos_lost=r['lost_alerts']))
 print(arm,len([r for r in rows if r['arm']==arm]))
save('verified_logs.csv',rows)
