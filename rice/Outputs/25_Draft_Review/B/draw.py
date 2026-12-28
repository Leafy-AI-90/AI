from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
import json,csv,sys
from collections import Counter
B=Path(__file__).resolve().parent
src=B.parents[1]/'24_Vetted_Training'/'Reannotation'
with (src/'regions.csv').open(encoding='utf-8-sig') as f: rows={int(r['order']):r for r in csv.DictReader(f) if 47<=int(r['order'])<=92}
assert list(rows)==list(range(47,93))
review='review' in sys.argv
if not review: readings={int(line.split()[0]):line.split(' ',3)[1:] for line in (B/'tracings.txt').read_text().splitlines() if line}
out=[]
for start in range(47,93,8):
    sheet=Image.new('RGB',(1280,4*354),'#15202b')
    draw=ImageDraw.Draw(sheet)
    for j,i in enumerate(range(start,min(start+8,93))):
        r=rows[i]
        x,y,s,w,h,a,b,c,d=map(int,[r[k] for k in 'crop_x crop_y crop_size width height trigger_x0 trigger_y0 trigger_x1 trigger_y1'.split()])
        with Image.open(src/r['original']) as im:
            orig=ImageOps.exif_transpose(im).convert('RGB')
        assert orig.size==(w,h)
        clean=Image.open(src/r['clean_crop']).convert('RGB')
        assert clean.tobytes()==orig.crop((x,y,x+s,y+s)).tobytes()
        X=640*(j%2)+24
        Y=354*(j//2)+32
        if i==54 and not review:
            # This patch extends past the clean crop, so expand the QC view.
            s+=35
            clean=orig.crop((x,y,x+s,y+s))
        sheet.paste(clean.resize((300,300)),(X,Y))
        for k in range(0,301,25):
            draw.line((X+k,Y-5,X+k,Y-1),'white')
            draw.line((X-5,Y+k,X-1,Y+k),'white')
            draw.line((X+300,Y+k,X+304,Y+k),'white')
            draw.line((X+k,Y+300,X+k,Y+305),'white')
            if k%50==0:
                draw.text((X+k,Y-5),str(k),'#b0d8ed',anchor='mb')
                draw.text((X-5,Y+k),str(k),'#b0d8ed',anchor='rm')
        W=210
        z=min(W/w,300/h)
        small=orig.resize((round(w*z),round(h*z)))
        sheet.paste(small,(X+321,Y))
        draw.rectangle((X+321+a*z,Y+b*z,X+321+c*z,Y+d*z),outline='#ff00ff',width=1)
        loc=clean.resize((70,70))
        ImageDraw.Draw(loc).rectangle(((a-x)*70/s,(b-y)*70/s,(c-x)*70/s,(d-y)*70/s),outline='#ff00ff')
        sheet.paste(loc,(X+535,Y))
        title=f"{i}  {r['region_id']}  {s}px"
        if not review:
            confidence,raw,obs=readings[i]
            polys=[]
            if raw not in ('unsure','no_lesion'):
                for p in raw.split('/'):
                    pts=[tuple(map(int,v.split(','))) for v in p.split('|')]
                    crop_size=int(r['crop_size'])
                    poly=[(round(x+u*crop_size/300),round(y+v*crop_size/300)) for u,v in pts]
                    assert all(0<=u<w and 0<=v<h for u,v in poly),(i,poly)
                    assert len(poly)==len(set(poly))>=3,(i,poly)
                    edges=list(zip(poly,poly[1:]+poly[:1]))
                    def sign(a,b,p):
                        return (b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0])
                    def intersects(a,b,c,d):
                        if any(min(a[k],b[k])>max(c[k],d[k]) or min(c[k],d[k])>max(a[k],b[k]) for k in range(2)):
                            return False
                        return sign(a,b,c)*sign(a,b,d)<=0 and sign(c,d,a)*sign(c,d,b)<=0
                    assert all(not intersects(*e,*f) for e in edges for f in edges if not set(e).intersection(f)),i
                    assert abs(sum(a[0]*b[1]-a[1]*b[0] for a,b in edges))>0
                    polys.append(poly)
                    pts=[(round(X+(u-x)*300/s),round(Y+(v-y)*300/s)) for u,v in poly]
                    draw.line(pts+pts[:1],'cyan',width=1)
            status='outlined' if polys else raw
            out.append(dict(region_id=r['region_id'],image_id=r['image_id'],status=status,polygons=polys,observation=obs,confidence=confidence))
            title+='   '+status+'   '+confidence
        draw.text((X,Y+307),title,'white')
    sheet.save(B/(('review' if review else 'qc')+str(start)+'.png'))
if not review:
    print(len(out),Counter(r['status'] for r in out))
    (B/'drafts.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')

