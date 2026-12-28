"""Compare the explicit live image API with locked masks and cached-map replay."""
from live_extra import live,here,root,fusion
from map17 import data,openmaps,read,savecsv,writejson,sha,np,policy
from PIL import Image
import json,base64,io
def image(im):
 f=io.BytesIO();im.save(f,format='PNG');return 'data:image/png;base64,'+base64.b64encode(f.getvalue()).decode()
def run():
 chosen=sha(root/'selected.json')
 dest=here/'Checks';dest.mkdir(exist_ok=True)
 checked=[];review=[]
 for group in ('screen','benchmark'):
  records,loader=data(group)
  checks={q['id']:q for q in read(here/(group+'_photos.csv'))}
  if group=='screen':
   ids,a,c,b=openmaps(group)
   m=np.load(root/'Maps/M_screen.npy',mmap_mode='r')
   selected=['Healthy0116','Healthy0191','Healthy0228','Rifat0002','Rifat0003','Rifat0004']
  else:
   selected=['PS77','PS78','PS76','RB13','Blast/BLAST2_031.JPG']
   stored={n:np.load(here/f'Masks/extra_veto_{n}.npz')['pred'] for n in (128,512)}
  for j,row in enumerate(records):
   uid=row['id']
   if uid not in selected:continue
   im=loader(row)
   q=checks[uid]
   current=live(im,(128,512))
   for n,(mask,details) in current.items():
    original=None
    if group=='benchmark':
     expect=stored[n][j]
    else:
     original=fusion.variants(im,a[j],c[j],b[j],m[j],side=n,zoom=None)['joint']
     if n==128:assert int(policy.regions(original)[1][1:].max(initial=0)>=8)==int(q['joint'])
     expect=np.zeros_like(original) if int(q['veto']) else original
    diff=int((mask!=expect).sum())
    assert int(details['alert'])==int(q['current']) and int(details['joint_alert'])==int(q['joint']) and diff==0,(uid,n,diff)
    assert q['reason']==(details['veto_reason'] or '')
    checked.append(dict(id=uid,group=group,previous_pixels=int(original.sum()) if original is not None else '',disagreement=diff,**details))
    if q['veto']=='1' and n==128:
     photo=im.resize((512,512),Image.Resampling.BICUBIC)
     review.append(dict(id=uid,reason=q['reason'],rgb=image(photo),before=image(Image.fromarray(original.astype('uint8')*255)),after=image(Image.fromarray(mask.astype('uint8')*255))))
   print(uid,details['alert'],details['veto_reason'],flush=True)
 assert chosen==sha(root/'selected.json') and len(checked)==22 and len(review)==3
 savecsv(dest/'parity.csv',checked)
 (dest/'healthy.html').write_text((here/'healthy_template.html').read_text(encoding='utf-8-sig').replace('__ROWS__',json.dumps(review)),encoding='utf8')
 print('Verified',len(checked))
if __name__=='__main__':run()
