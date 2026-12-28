"""Secondary same-collection check. Uses only photo labels, never changes checkpoints."""
from benchmark import *
from inject import fp,jd
from scipy.ndimage import label
@torch.inference_mode()
def run():
 rows=read(jd/'dedup_review.csv')
 meta=read(root/'03_Annotations/Rifat/manifest.csv')
 keep=set(r['id'] for r in read(runs/'with_annotations/additional.csv') if r['status']=='fit')
 compared=[r for r in meta if r['id'] in keep]
 a=np.stack([fp(Image.open(jd/r['original'])) for r in compared]).reshape(-1,32,32)
 refs=np.concatenate([np.rot90(b,k,(1,2)) for b in [a,a.transpose(0,2,1)] for k in range(4)]).reshape(-1,1024)
 skip={r['canonical_id'] for r in rows if r['id'] in {m['id'] for m in meta}}
 models=[model(t) for t in tags]
 candidates=[r for r in rows if r['status']=='review' and r['id'] not in skip]
 assert len(candidates)==1268-len(skip)
 log=[];detail=[];res=[]
 for i in range(0,len(candidates),32):
  imgs=[];batch=[]
  for r in candidates[i:i+32]:
   with Image.open(jd/r['path']) as im:
    im.draft('RGB',(480,480));im=im.convert('RGB');sim=float((refs@fp(im)).max())
    log.append(dict(id=r['id'],corr=sim,status='similarity_hold' if sim>=.88 else 'screen'))
    if sim<.88:imgs.append(prep(im));batch.append(r)
  if not imgs:continue
  x=torch.stack(imgs)
  for j,(e,h,t) in enumerate(models):
   if j!=1:features=cache(e,x)
   masks=probs(h,features)[:,0].numpy()>=t
   for r,mask in zip(batch,masks):
    cc,n=label(mask,np.ones((3,3)))
    largest=int(np.bincount(cc.ravel())[1:].max(initial=0))
    detail.append(dict(method=tags[j],id=r['id'],source_label='Healthy' if r['id'].startswith('Healthy') else 'Blast',path=r['path'],area=int(mask.sum()),largest=largest,flag=int(largest>=8)))
  if i%160==0:print(i,len(candidates),flush=True)
 for tag in tags:
  for cl in ['Healthy','Blast']:
   group=[r for r in detail if r['method']==tag and r['source_label']==cl]
   res.append(dict(method=tag,source_label=cl,photos=len(group),any_predicted=sum(r['area']>0 for r in group),flagged=sum(r['flag'] for r in group),flag_rate=np.mean([r['flag'] for r in group]),mean_predicted_fraction=np.mean([r['area'] for r in group])/16384))
 savecsv(out/'photo_screen.csv',res);savecsv(out/'photo_screen_details.csv',detail);savecsv(out/'photo_screen_split.csv',log)
if __name__=='__main__':run()
