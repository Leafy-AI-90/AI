from pathlib import Path
import json,hashlib,csv
here=Path(__file__).resolve().parent
r=here.parent
dest=r/'Historical'
def read(path):return path.read_text(encoding='utf-8-sig')
def load(path):
 with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
rows=load(dest/'roster.csv')
h=hashlib.sha256((dest/'roster.csv').read_bytes()).hexdigest()
assert len(rows)==len({q['id'] for q in rows})==len({q['sha256'] for q in rows})==477
for q in rows:
 for k in ('link','thumb'):assert (dest/q[k]).is_file()
audit={q['id']:q['composition'] for q in load(r/'Audit/composition.csv')}
pairs=load(r/'Exposure/matches.csv')
shifted={x['id'] for x in pairs if x['match_type']=='partial_variant'}
hits=[]
for q in rows:
 uid=q['id'];q['composition']=audit[uid]
 found=[x for x in pairs if x['id']==uid ]
 assert all(x['sha']==q['sha256'] for x in found)
 q['zen']='partial' if uid in shifted else 'full' if found else ''
 q['zen_names']=[x['member'].split('/')[-1] for x in found]
 if q['zen']:hits.append(dict(id=uid,sha256=q['sha256'],match=q['zen'],reference=' | '.join(q['zen_names']),models=q['models']))
assert len(hits)==41 and sum(x['match']=='full' for x in hits)==39
with (dest/'counterparts.csv').open('w',encoding='utf8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=hits[0].keys());w.writeheader();w.writerows(hits)
batch=dict(hash=h,photos=rows)
payload=json.dumps(batch,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
app=read(here/'retro.html').replace('__DATA__',payload).replace('__APP__',read(here/'retro.js'))
(dest/'Review.html').write_text(app,encoding='utf8')
(dest/'Healthy.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Healthy training photos</title><meta http-equiv="refresh" content="0;url=Review.html#healthy"><a href="Review.html#healthy">Open the 218 healthy training inputs</a></html>',encoding='utf8')
(dest/'Counterparts.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Zenodo overlap</title><meta http-equiv="refresh" content="0;url=Review.html#counterparts"><a href="Review.html#counterparts">Historical photos with visual matches</a></html>',encoding='utf8')
print('Healthy.html 218, Review.html 477. Export Historical_framing_'+h[:10]+'.json')
