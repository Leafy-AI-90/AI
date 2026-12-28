from approve import *
import io,base64,os,json,zipfile
from scipy.ndimage import binary_dilation,label
from PIL import ImageFont,ImageDraw
rv=root/'Review'
def rel(p):return Path(os.path.relpath(p,rv)).as_posix()
def jpg(im):
 a=io.BytesIO();im.save(a,format='JPEG',quality=95,subsampling=0)
 return 'data:image/jpeg;base64,'+base64.b64encode(a.getvalue()).decode()
def draw(im,mask,box,n,color):
 img=im.crop(box).resize((n,n),Image.Resampling.BICUBIC)
 if mask is None:return img
 a=mask.crop(box)
 b=np.asarray(a.resize((n,n),Image.Resampling.NEAREST))>127
 if a.width>n:
  b|=np.asarray(a.resize((n,n),Image.Resampling.BOX))>25
 px=np.array(img);px[binary_dilation(b,iterations=max(1,n//240))^b]=color
 return Image.fromarray(px)
def run():
 rows=read(root/'Decisions/round2.csv')
 index={}
 for s in ('Other','Photos'):
  p=root/'Iterations'/s
  if not (p/'manifest.csv').exists():continue
  for r in read(p/'manifest.csv'):index[r['id']]=(p/r['mask'],r['note'])
 meta=[];cards=[];sheets={}
 for v in rows:
  uid=v['id']
  if uid not in index:continue
  img=out/v['photo'];old=out/v['mask'];new,note=index[uid]
  im=Image.open(img).convert('RGB');a=Image.open(old).convert('L');b=Image.open(new).convert('L')
  assert a.size==b.size==im.size and set(np.unique(b))=={0,255}
  first=np.array(a)>127;last=np.array(b)>127
  added=int((last&~first).sum());removed=int((first&~last).sum())
  confirmed=v['action']=='confirm'
  if confirmed:assert not (added+removed),uid
  if v['action']=='additions' and removed:print('check approved original',uid,removed)
  if not (added+removed) and not confirmed:print('no change',uid)
  _,n=label(last,np.ones((3,3)))
  l,t,r,d=Image.fromarray(first|last).getbbox()
  side=max(32,round(max(r-l,d-t)*1.36));xx=int((r+l-side)/2);yy=int((d+t-side)/2)
  def start(q,m):return min(max(q,0),m-side) if side<=m else (m-side)//2
  x=start(xx,im.width);y=start(yy,im.height)
  roi=(x,y,x+side,y+side)
  imgs=[draw(im,m,roi,512,c) for m,c in [(None,None),(a,[255,179,55]),(b,[25,246,241])]]
  row=dict(id=uid,source=v['source'],status='confirmed' if confirmed else 'draft',decision='confirmed' if confirmed else 'pending',request=v['reviewer_note'],note=note,regions=n,added_px=added,removed_px=removed,width=im.width,height=im.height,photo=rel(img),original_mask=rel(old),mask=rel(new),mask_sha256=sha(new),old_sha256=sha(old))
  meta.append(row);cards.append(dict(**row,original=jpg(imgs[0]),first=jpg(imgs[1]),outlined=jpg(imgs[2])))
  group='Confirmations' if confirmed else 'Hasan' if v['source']=='Photos' else 'Other'
  sheets.setdefault(group,[]).append((uid,imgs))
 for key,items in sheets.items():
  cols=3 if key=='Confirmations' else 4
  w=107;h=138
  canvas=Image.new('RGB',(cols*(3*w+9)+4,44+((len(items)+cols-1)//cols)*h),'#112331')
  dr=ImageDraw.Draw(canvas);ft=ImageFont.truetype('arialbd.ttf',15)
  for x,strg,c in [(8,'Unmarked crop','white'),(163,'1   Previous','#ffc577'),(301,'2   Revised' if key!='Confirmations' else '2   Confirmed','#61fff7')]:dr.text((x,10),strg,fill=c,font=ImageFont.truetype('arialbd.ttf',18))
  for j,(uid,ims) in enumerate(items):
   x=5+j%cols*(3*w+9);y=44+(j//cols)*h
   for k,b in enumerate(ims):canvas.paste(b.resize((w,w),Image.Resampling.LANCZOS),(x+k*(w+1),y))
   dr.text((x+1,y+w+3),uid,fill='white',font=ft)
  canvas.save(rv/(key+'.jpg'),quality=96,subsampling=0)
 print(len(meta),collections.Counter(r['status'] for r in meta))
 if len(meta)!=26:return
 assert len(index)==26
 save(rv/'annotations.csv',meta)
 page=(root/'Code/template.html').read_text(encoding='utf-8-sig').replace('DATA_HERE',json.dumps(cards,ensure_ascii=True).replace('</','<\\/'))
 (rv/'Review_round2.html').write_text(page,encoding='utf8')
 print('regions to vet',sum(r['regions'] for r in meta if r['status']=='draft'))
if __name__=='__main__':run()
