from pathlib import Path
import sys,ast,numpy as np,shutil,collections
from PIL import Image
from scipy.ndimage import label
folder=Path(__file__).resolve().parents[1];outputs=folder.parent
sys.path.insert(0,str(outputs/'09_Reviewed/Code'))
from approve import read,save,sha
prior=outputs/'09_Reviewed';review=prior/'Review'
def main():
 dest=folder/'Decisions'
 for name in ('Leafy_review_decisions.csv','Leafy_review_round2.csv'):
  f=Path.home()/'Downloads'/name
  if not (dest/name).exists():shutil.copyfile(f,dest/name)
  assert sha(f)==sha(dest/name)
 assert sha(dest/'Leafy_review_decisions.csv')==sha(prior/'Decisions/user_decisions.csv')
 base=read(prior/'Decisions/audit.csv')
 dec=read(dest/'Leafy_review_round2.csv')
 m={r['id']:r for r in read(review/'annotations.csv')}
 d={r['id']:r for r in dec}
 assert len(m)==len(d)==len(dec)==26 and set(m)==set(d)=={r['id'] for r in base if r['action']!='approved'}
 old={r['id']:r for r in read(outputs/'04_Models/all95/additional.csv') if r['status']=='fit'}
 co={r['id']:ast.literal_eval(r['crop_xy']) for r in read(outputs/'03_Annotations/Rifat/manifest.csv')}
 scope={r['id']:r for r in read(review/'clear_audit.csv')}
 new=[]
 for r in base:
  uid=r['id'];prev=old[uid];p=outputs/r['photo'];mk=outputs/r['mask']
  assert sha(p)==r['image_sha256']==prev['hash'] and sha(mk)==r['mask_sha256']
  img=Image.open(p)
  if uid in d:
   z=m[uid];vote=d[uid]
   assert vote['decision'] in ('accept','confirmed') and z['old_sha256']==sha(mk)
   mk=(review/z['mask']).resolve();assert sha(mk)==vote['mask_sha256']==z['mask_sha256']
   clear=review/'ProposedClear'/(uid+'.png');assert sha(clear)==scope[uid]['proposed_clear_sha']
   v=np.asarray(Image.open(clear))>127;decision='round2_'+vote['decision']
  else:
   assert r['decision']=='accept' and r['approved_v1']=='1'
   assert sha(outputs/prev['valid_or_ignore'])==prev['scope_sha'] and sha(outputs/prev['mark'])==prev['mask_sha']
   w=np.asarray(Image.open(outputs/prev['valid_or_ignore']))>127
   v=(~w if int(prev['invert']) else w)&(np.asarray(Image.open(outputs/prev['mark']))<=127)
   if r['source']=='Rifat':
    can=Image.new('L',(1000,1000));can.paste(Image.fromarray(np.uint8(v)*255),co[uid])
    v=np.asarray(can.resize(img.size,Image.Resampling.NEAREST))>127
   decision='round1_accept'
  b=np.asarray(Image.open(mk));assert set(np.unique(b))=={0,255}
  assert b.shape==v.shape==img.size[::-1] and v.any() and not (v&(b>0)).any(),uid
  c=dest/'Clear'/(uid+'.png');Image.fromarray(np.uint8(v)*255).save(c)
  new.append(dict(id=uid,source=r['source'],photo=r['photo'],mask=mk.relative_to(outputs).as_posix(),clear=c.relative_to(outputs).as_posix(),image_sha256=sha(p),mask_sha256=sha(mk),clear_sha256=sha(c),approval=decision,regions=label(b,np.ones((3,3)))[1]))
 assert len(new)==len({r['image_sha256'] for r in new})==95
 save(folder/'approved.csv',new)
 print(collections.Counter(r['approval'] for r in new),sum(r['regions'] for r in new))
if __name__=='__main__':main()
