"""Post-decision replay to separate decoder resolution and EXIF orientation on all 23."""
from score17 import *
from PIL import ImageOps
def decode(path,draft,rotate):
 with Image.open(path) as im:
  exif=im.getexif().get(274,1)
  if draft:im.draft('RGB',(480,480))
  return (ImageOps.exif_transpose(im) if rotate else im).convert('RGB'),exif
@torch.inference_mode()
def run():
 require=jsonfile(here/'decision.json')
 assert sha(root/'selected.json')==require['sha']
 rr=read(out/'12_Augmentation/Healthy/validation.csv')
 archive={(q['id'],q['model']):int(q['flag']) for q in read(prior/'Independent/Results/external_photos.csv')}
 native={(q['id'],q['model']):int(q['flag']) for q in read(here/'external_photos.csv')}
 mod,net=runner()
 process=prepare()
 summary=[];items=[]
 for name,draft,rotate in [('draft_stored',True,False),('draft_rotated',True,True),('full_stored',False,False),('native',False,True)]:
  for j in range(0,len(rr),4):
   block=rr[j:j+4]
   images=[decode(out/q['photo'],draft,rotate) for q in block]
   imlist=[i[0] for i in images]
   for q,(im,exif),x,y,z in zip(block,images,*process(imlist),strict=True):
    m=new_map(im,x,y,net)
    ctrlm=assess(im,x,y,z,128);ctrlm.update(direct(im,m,y,128))
    allflags={k:flag(v) for k,v in ctrlm.items()}
    allflags.update(flags(mod,im,x,y,z,m))
    for k,v in allflags.items():
     if name=='native':assert native[q['id'],k]==v
     if name=='draft_stored' and k in ctrl:assert archive[q['id'],k]==v
     items.append(dict(id=q['id'],model=k,decode=name,draft=int(draft),orient=int(rotate),exif=exif,width=im.width,height=im.height,flag=v,largest=component(ctrlm[k]) if k in ctrlm else ''))
  for k in names:
   flagged=[u['id'] for u in items if u['model']==k and u['decode']==name and u['flag']]
   summary.append(dict(decode=name,model=k,n=len(rr),alerts=len(flagged),ids=' '.join(flagged)))
  print(summary[-1],flush=True)
 assert len(items)==920
 savecsv(here/'external_2x2.csv',summary);savecsv(here/'external_orientation.csv',items)
if __name__=='__main__':run()
