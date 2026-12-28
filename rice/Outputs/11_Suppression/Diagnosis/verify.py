from derive import *
import re
a=read(out/'healthy_alerts.csv');bench=root/'11_Suppression/Benchmark'
assert len(a)==123 and len(set(r['id'] for r in a))==123
raw=(out/'Review.html').read_text(encoding='utf8')
encoded=json.loads(raw.split('const data=')[1].split(';\nconst get=')[0])
assert a==encoded
for r in a:
 f=(out/r['source_file']).resolve()
 assert f==(src/r['path']).resolve() and hashlib.sha256(f.read_bytes()).hexdigest()==r['sha256']
 with Image.open(out/'images'/(r['id']+'.jpg')) as im:assert im.size==(1008,336);im.verify()
for k in range(1,7):Image.open(out/f'review_{k}.jpg').verify()
print('Gallery checked',len(a))
old=read(bench/'per_screen.csv')
rows=[];detail=[];lookup={r['id']:r for r in a}
for name in sorted(set(r['method'] for r in old)):
 g=[r for r in old if r['method']==name]
 assert len(g)==894
 ids=[r['id'] for r in g if r['label']=='Healthy' and r['flag']=='1']
 assert set(ids)<=set(lookup)
 counts=Counter(lookup[uid]['visual_group'] for uid in ids)
 rows.append(dict(method=name,alerts=len(ids),**{c:counts[c] for c in classes.values()},blast_flags=sum(int(r['flag']) for r in g if r['label']=='Blast')))
 for r in a:detail.append(dict(id=r['id'],method=name,remaining=int(r['id'] in ids),visual_group=r['visual_group'],note=r['observed_cue']))
save('residual_counts.csv',rows);save('residual_ids.csv',detail)
print('strict counts',[r for r in rows if r['blast_flags']==452 and r['alerts']<123])

