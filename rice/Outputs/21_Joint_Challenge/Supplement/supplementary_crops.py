"""Contact sheets for strict target gains, losses and isolated proposals."""
from additional21 import *
from scipy import ndimage as nd
from PIL import ImageDraw,ImageFont
from collections import defaultdict
def font(n):return ImageFont.truetype(os.environ['WINDIR']+'/Fonts/segoeuib.ttf',n)
def build():
 d=s.ds();rr=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 ids=[r['id'] for r in rr]
 preview=dest/'Review';preview.mkdir(exist_ok=True)
 links=[]
 def render(name,title,cases):
  for start in range(0,len(cases),6):
   block=cases[start:start+6];h=124+258*len(block)
   canvas=Image.new('RGB',(1120,h),'#f3f6f1');g=ImageDraw.Draw(canvas)
   def text(x,y,t,n=17):g.text((x,y),t,font=font(n),fill='#123a31')
   text(20,14,title+'    /    '+str(start+1)+'–'+str(start+len(block))+' of '+str(len(cases)),26)
   text(20,54,'Cyan marks the reference outline. Gold marks a prediction. White indicates overlap of the two edges.',16)
   for x,label in [(20,'Case'),(300,'Image'),(572,'Joint veto'),(843,'Both')]:text(x,84,label,19)
   for j,q in enumerate(block):
    row=118+j*258
    uid=q['id'];idx=ids.index(uid);n=int(q['grid']);sid=q.get('region')
    im,y=d.pair(rr[idx]);im=im.resize((512,512),Image.Resampling.BICUBIC)
    gt=np.asarray(y.resize((n,n),Image.Resampling.NEAREST))>127
    a=stacks[primary,n][idx];p=stacks['Both',n][idx]
    obj=gt if sid else p
    labels,_=nd.label(obj,np.ones((3,3)))
    center=labels==int(sid or q['prediction'])
    assert center.any()
    yy,xx=np.where(center);span=max(64,3*(max(np.ptp(xx),np.ptp(yy))+1)*512//n);span=min(512,span)
    x0=max(0,min(512-span,int((xx.mean()+.5)*512/n-span/2)));y0=max(0,min(512-span,int((yy.mean()+.5)*512/n-span/2)))
    box=(x0,y0,x0+span,y0+span)
    text(20,row+10,uid.split('/')[-1],18)
    text(20,row+43,f'{n} grid',18)
    if sid:
     text(20,row+78,'Reference #'+sid)
     text(20,row+109,q['band']+' · '+q['change'])
    else:
     text(20,row+78,'Prediction #'+q['prediction'])
     text(20,row+109,('Strict match' if int(q['matched']) else 'Unmatched'))
     text(20,row+140,'Overlap '+q['overlap']+' px')
    text(20,row+180,'Area '+q['area']+' px')
    pic=im.crop(box).resize((246,246),Image.Resampling.BICUBIC)
    canvas.paste(pic,(300,row))
    def edge(v):
     z=v&~nd.binary_erosion(v,structure=np.ones((3,3)))
     return np.asarray(Image.fromarray(z).resize((512,512),Image.Resampling.NEAREST).crop(box).resize((246,246),Image.Resampling.NEAREST))
    for x,v in [(572,a),(843,p)]:
     raw=(np.asarray(pic).astype('float32')*.76).astype('uint8')
     red=edge(gt);blue=edge(v)
     raw[red]=[35,235,255];raw[blue]=[255,188,47];raw[red&blue]=255
     canvas.paste(Image.fromarray(raw),(x,row))
   file=name+'_'+str(start//6+1).zfill(2)+'.png'
   canvas.save(preview/file)
   links.append((title,file,len(block)))
 stacks={(k,n):load_mask(k,n)[1] for k in [primary,'Both'] for n in (128,512)}
 targets=[r for r in read(dest/'identities.csv') if r['model']=='Both']
 additions=[r for r in read(dest/'predictions.csv') if r['model']=='Both' and r['added_component']=='1']
 render('Targets','Reference match changes',targets)
 render('Proposals','Additional separate components',additions)
 if links:
  text='<!doctype html><html lang="en"><meta charset="utf-8"><title>Candidate review</title><style>body{max-width:1200px;margin:24px auto;background:#f4f7f2;font:16px/1.6 Segoe UI,sans-serif;color:#123a31}img{max-width:100%}a{color:#175a4b}</style><h1>Individual reference and prediction changes</h1><p>Both branches active. Locations are centered on the reference or new predicted component. Unmatched predictions can overlap a target without meeting the strict matching rule. Brown-spot photos have no blast reference.</p>'
  for title,file,n in links:text+=f'<h2><a href="{file}">{title} · {file}</a></h2><img alt="{title}" loading="lazy" src="{file}">'
  (preview/'Cases.html').write_text(text+'</html>',encoding='utf8')
 print(links,flush=True)
if __name__=='__main__':build()
