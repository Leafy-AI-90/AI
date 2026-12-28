"""Build a local, network-free file:// review. No decisions or training outputs."""
from pathlib import Path
import csv, hashlib, json, sys, re
from PIL import Image
from collections import Counter
root=Path(__file__).resolve().parent
core=root/'Core'
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def outline(p):
 with Image.open(p) as im:
  assert im.size==(128,128)
  pixels={(x,y) for y in range(128) for x in range(128) if im.getpixel((x,y))}
 # Exact boundary segments and interior hit targets in 128 grid coordinates.
 edges=[];boxes=[]
 for x,y in sorted(pixels):
  boxes.append(f'M{x} {y}h1v1h-1z')
  for u,v,i,j,k in [(-1,0,0,0,'v1'),(1,0,1,0,'v1'),(0,-1,0,0,'h1'),(0,1,0,1,'h1')]:
   if (x+u,y+v) not in pixels:edges.append(f'M{x+i} {y+j}'+k)
 return ''.join(edges),''.join(boxes),len(pixels)
manifest=read(core/'regions.csv')
assert len(manifest)==len({r['region_id'] for r in manifest})==194
assert len({r['image_id'] for r in manifest})==108
cats='edge tip streak spot discoloration damage occlusion background unclear'.split()
proposals={}
for i in range(1,10):
 file=root/'Batches'/f'{i:02d}.csv'
 if not file.exists() and '--preview' in sys.argv:continue
 part=read(file)
 assert sorted(v['region_id'] for v in part)==sorted(v['region_id'] for v in manifest if (int(v['ordinal'])-1)//12+1==i),file
 for r in part:
  assert r['category'] in cats and r['flag'] in ('label_check','uncertain','routine') and r['confidence'] in ('high','medium','low') and r['observation'].strip(),r
  proposals[r['region_id']]=r
second={}
for f in sorted((root/'QA').glob('second*.csv')):
 for q in read(f):
  rid=q['region_id']
  assert rid in proposals and rid not in second and q['category'] in cats and q['confidence'] in ('low','medium','high') and q['flag'] in ('routine','uncertain','label_check') and q['observation'].strip(),(f,rid)
  second[rid]=q
rows=[];photos={};master=[]
def priority(*flags):return max(flags,key=['','routine','uncertain','label_check'].index)
def write(name,records):
 with (root/name).open('w',encoding='utf-8-sig',newline='') as stream:
  w=csv.DictWriter(stream,fieldnames=list(records[0]));w.writeheader();w.writerows(records)

for v in manifest:
 rid=v['region_id'];uid=v['image_id'];img=core/v['image'];assert img.is_file()
 assert re.fullmatch('Healthy[0-9]{4}-R[0-9]{2}',rid)
 if uid not in photos:photos[uid]=sha(img)
 mask=core/'Regions'/(rid+'.png')
 path,hit,count=outline(mask)
 assert count==int(v['area'])
 origin={k:int(v[k]) for k in ['width','height','area','x0','x1','y0','y1','ordinal']}
 rec=proposals.get(rid,dict(region_id=rid,category='unclear',confidence='low',observation='Pending batch inspection',flag='uncertain'))
 alt=second.get(rid,{})
 rec={key:rec[key] for key in ['region_id','category','confidence','observation','flag']}
 rec.update({'second_'+k:alt.get(k,'') for k in ['category','confidence','observation','flag']})
 rec.update(disagreement=int(bool(alt) and rec['category']!=alt['category']),priority=priority(rec['flag'],rec['second_flag']))
 rows.append(dict(**rec,**origin,image_id=uid,image='Core/'+v['image'],image_sha256=photos[uid],mask_sha256=sha(mask),edge=path,hit=hit,peak=float(v['peak']),sheet='Core/'+v['sheet']))
 master.append(dict(v,**rec,image=rows[-1]['image'],trigger='Core/'+v['trigger'],sheet=rows[-1]['sheet'],mask='Core/Regions/'+rid+'.png',mask_sha256=rows[-1]['mask_sha256'],image_sha256=photos[uid]))
if '--preview' not in sys.argv:
 summaries=[]
 for uid in photos:
  region=[r for r in rows if r['image_id']==uid]
  q=region[0];assert q['area']==max(r['area'] for r in region)
  summaries.append(dict(image_id=uid,ordinal=q['ordinal'],image=q['image'],image_sha256=q['image_sha256'],primary_region=q['region_id'],category=q['category'],priority=priority(*(r['priority'] for r in region)),regions=len(region),disagreements=sum(r['disagreement'] for r in region),primary_flag=q['flag'],primary_priority=q['priority'],primary_second_category=q['second_category']))
 write('master.csv',master);write('photos.csv',summaries)
 print('QA',len(second),'disagreements',sum(r['disagreement'] for r in rows),'regions',Counter(r['priority'] for r in rows),'photos',Counter(r['priority'] for r in summaries))
key=hashlib.sha256(json.dumps([(r['region_id'],r['image_sha256'],r['mask_sha256']) for r in rows]).encode()).hexdigest()
data=dict(rows=rows,hash=key,cats=cats)
template=(root/'review_template.html').read_text(encoding='utf-8-sig')
assert template.count('__DATA__')==1
dst=root/('Review.preview.html' if '--preview' in sys.argv else 'Review.html')
dst.write_text(template.replace('__DATA__',json.dumps(data,ensure_ascii=True,separators=(',',':')).replace('<',r'\u003c')),encoding='utf-8')
print(dst.name,len(proposals),len(rows),len(photos),Counter(r['flag'] for r in proposals.values()),key)

