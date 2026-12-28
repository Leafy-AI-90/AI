"""Analytical contact sheets for flagged healthy and missed blast photo review."""
from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
from scipy.ndimage import label,binary_dilation
import numpy as np,csv
D=Path(__file__).resolve().parent;O=D.parents[1]
out=D/'Review'
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',15)
title=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',17)
def run():
 out.mkdir(exist_ok=True)
 rows=read(D/'screen.csv')
 with np.load(D/'masks128.npz') as z:
  assert list(z['ids'])==[r['id'] for r in rows]
  raw=z['raw'];a=z['incumbent'];b=z['combined']
 index=[]
 for tag,subset in [('healthy',[i for i,r in enumerate(rows) if r['label']=='Healthy' and r['A_alert']=='1']),('miss',[i for i,r in enumerate(rows) if r['label']=='Blast' and r['A_alert']=='0'])]:
  for offset in range(0,len(subset),20):
   group=subset[offset:offset+20];fn=f'{tag}_{1+offset//20:02d}.jpg'
   sheet=Image.new('RGB',(1600,51+228*((len(group)+3)//4)),(22,32,42))
   d=ImageDraw.Draw(sheet)
   use=tag=='healthy'
   d.text((8,5),'Healthy label, A alert' if use else 'Blast label, no A alert',font=title,fill='#ffffff')
   d.text((250,5),'Left: full view and crop box. Right: local detail with mask outline. Teal: A filtered. Orange: raw only. Magenta ticks: peak when no pixels.',font=font,fill='#eeeeee')
   d.text((8,26),'Numbers give A peak and largest raw component at 128. V marks a combined veto. Focus is the largest A component or the raw peak.',font=font,fill='#d8dce0')
   for k,i in enumerate(group):
    r=rows[i]
    with Image.open(O/'02_Sources/JournalData'/r['path']) as im:
     im.draft('RGB',(480,480));base=im.convert('RGB')
    mask=a[i]
    ids,n=label(mask,np.ones((3,3)))
    if use and n:
     count=np.bincount(ids.ravel());loc=ids==1+count[1:].argmax()
     yy,xx=np.where(loc)
     px,py=int(xx.mean()),int(yy.mean())
     span=min(128,max(36,max(np.ptp(xx),np.ptp(yy))+14))
    else:
     px=int(r['peak_x']);py=int(r['peak_y']);span=46
    x=max(0,min(px-span//2,128-span));y=max(0,min(py-span//2,128-span))
    w,h=base.size
    overview=base.copy();overview.thumbnail((191,191))
    cx=(k%4)*400;cy=51+(k//4)*228
    ox=cx+96-overview.width//2;oy=cy+95-overview.height//2
    sheet.paste(overview,(ox,oy))
    d.rectangle((ox+x*overview.width/128,oy+y*overview.height/128,ox+(x+span)*overview.width/128,oy+(y+span)*overview.height/128),outline='#ffbe00',width=2)
    crop=base.crop((round(x*w/128),round(y*h/128),round((x+span)*w/128),round((y+span)*h/128))).resize((192,192),Image.Resampling.BICUBIC)
    pixels=np.array(crop)
    for m,color in [(raw[i],(255,125,5)),(mask,(0,255,219))]:
     u=np.asarray(Image.fromarray(m[y:y+span,x:x+span]).resize((192,192),Image.Resampling.NEAREST))
     edge=binary_dilation(u,np.ones((3,3)),iterations=2)&~u
     pixels[edge]=color
    crop=Image.fromarray(pixels)
    if not raw[i].any():
     dr=ImageDraw.Draw(crop)
     u=(px+.5-x)*192/span;v=(py+.5-y)*192/span
     for s in (-1,1):
      dr.line((u+s*4,v,u+s*11,v),fill='#ff00df',width=2);dr.line((u,v+s*4,u,v+s*11),fill='#ff00df',width=2)
    sheet.paste(crop,(cx+198,cy))
    line=f"{offset+k+1:03d}  {r['id']}  p {float(r['peak']):.3f}  n {r['raw_largest']}"+('  V' if use and r['combined_alert']=='0' else '')
    d.text((cx+5,cy+195),line,font=title,fill='white')
    index.append(dict(id=r['id'],page=fn,tile=k+1,number=offset+k+1,target=tag))
   sheet.save(out/fn,quality=93)
 with (D/'review_index.csv').open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=index[0].keys());w.writeheader();w.writerows(index)
 print(len(index),flush=True)
if __name__=='__main__':run()
