from pathlib import Path
from PIL import Image,ImageDraw
import json,hashlib,sys,csv
sys.path.insert(0,str(Path('../phase2/src').resolve()))
import os
os.chdir('../phase2')
from validate import verify
source=Path('../phase3/data/review.json')
review=json.loads(source.read_text(encoding='utf-8-sig'))
counts=verify(review)
assert counts==dict(accept=108,reject=2,flag=1)
meta=json.loads(Path('review/drafts.json').read_text(encoding='utf8'))
os.chdir('../phase3')
rows=[]
for p,m in zip(review['photos'],meta['photos']):
    k=p['id']
    im=Image.open('../phase2/queue/'+k+'.jpg').convert('RGB')
    assert im.size==(p['width'],p['height'])
    d=ImageDraw.Draw(im,'RGBA')
    w,h=im.size
    for x in range(50,w,50):
        d.line((x,0,x,h),fill=(255,255,255,60))
        for y in [0,h-14]: d.text((x,y),str(x),fill='white',stroke_width=1,stroke_fill='black')
    for y in range(50,h,50):
        d.line((0,y,w,y),fill=(255,255,255,60))
        for x in [0,w-25]:d.text((x,y),str(y),fill='white',stroke_width=1,stroke_fill='black')
    for l in p['leaves']:
        color=dict(accept=(0,255,130),flag=(255,170,0),reject=(255,40,60))[l['state']]
        pts=list(map(tuple,l['xy']))
        d.polygon(pts,fill=color+(65,),outline=color+(255,),width=2)
        d.text(tuple(l['tap']),str(l['id']),fill='white',stroke_width=1,stroke_fill='black')
        if l['state']!='accept':continue
        mask=Image.new('L',im.size)
        ImageDraw.Draw(mask).polygon(pts,fill=255)
        name=k+'_'+str(l['id'])
        mask.save('data/masks/'+name+'.png')
        rows.append(dict(name=name,photo=k,leaf=l['id'],split='validation' if 'validation' in m['prior'] else 'train',group=m['group'],tx=l['tap'][0],ty=l['tap'][1],width=w,height=h,license=m['license'],credit=m['author'],page=m['page'],sha=m['sha']))
    im.save('guides/'+k+'.jpg',quality=96,subsampling=0)
with open('data/manifest.csv','w',encoding='utf8',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
assert len(rows)==108 and sum(r['split']=='train' for r in rows)==96
assert not {r['group'] for r in rows if r['split']=='train'} & {r['group'] for r in rows if r['split']=='validation'}
print(counts,len(review['photos']),hashlib.sha256(Path('data/review.json').read_bytes()).hexdigest())
