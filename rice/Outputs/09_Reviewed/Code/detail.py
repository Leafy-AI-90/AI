from review import *
from scipy.ndimage import binary_dilation
import ast
rows=read(rv/'annotations.csv')
prior={r['id']:r for r in read(out/'04_Models/all95/additional.csv')}
co={r['id']:ast.literal_eval(r['crop_xy']) for r in read(out/'03_Annotations/Rifat/manifest.csv')}
patches=[];log=[];qa=rv/'ProposedClear';qa.mkdir(exist_ok=True)
for r in rows:
 uid=r['id'];pr=prior[uid]
 im=Image.open(rv/r['photo']).convert('RGB')
 before=np.asarray(Image.open(rv/r['original_mask']))>127
 after=np.asarray(Image.open(rv/r['mask']))>127
 valid=np.asarray(Image.open(out/pr['valid_or_ignore']))>127
 neg=(~valid if int(pr['invert']) else valid)&(np.asarray(Image.open(out/pr['mark']))<=127)
 if pr['source']=='Rifat':
  canvas=Image.new('L',(1000,1000));canvas.paste(Image.fromarray(np.uint8(neg)*255),co[uid])
  neg=np.asarray(canvas.resize(im.size,Image.Resampling.NEAREST))>127
 safe=neg&~binary_dilation(after|before)
 assert not (safe&after).any()
 Image.fromarray(np.uint8(safe)*255).save(qa/(uid+'.png'))
 log.append(dict(id=uid,before_clear=int(neg.sum()),conflicts=int((neg&after).sum()),after_clear=int(safe.sum()),positive_mask_sha=r['mask_sha256'],proposed_clear_sha=sha(qa/(uid+'.png')),status=r['status']))
 comp,n=label(after,np.ones((3,3)))
 for j in range(1,n+1):
  target=comp==j
  if (target&before).any():continue
  yy,xx=np.where(target);size=max(18,round(max(np.ptp(yy)+1,np.ptp(xx)+1)*1.8))
  x=max(0,min(im.width-size,int((xx.min()+xx.max()-size)/2)));y=max(0,min(im.height-size,int((yy.min()+yy.max()-size)/2)))
  a,b=(draw(im,z,(x,y,x+size,y+size),118,(20,255,235)) for z in (None,Image.fromarray(np.uint8(target)*255)))
  patches.append((uid,j,a,b,int(target.sum()),bool((target&neg).any())))
s=Image.new('RGB',(5*246,44+147*((len(patches)+4)//5)),'#122230')
dr=ImageDraw.Draw(s);f=ImageFont.truetype('arialbd.ttf',14)
dr.text((8,10),'Added separate marks    /    Original and proposed outline        •        Amber IDs overlap a prior clear patch',font=ImageFont.truetype('arialbd.ttf',19),fill='white')
for i,(uid,j,a,b,n,warn) in enumerate(patches):
 x=(i%5)*246+3;y=(i//5)*147+44;s.paste(a,(x,y));s.paste(b,(x+119,y))
 dr.text((x,y+121),f'{uid}   #{j}    {n} px',font=f,fill='#ffb744' if warn else 'white')
s.save(rv/'Additional_marks.jpg',quality=96,subsampling=0)
save(rv/'clear_audit.csv',log)
print(len(patches), 'new separate components',sum(r['conflicts'] for r in log),'conflicting pixels',min(r['after_clear'] for r in log))

