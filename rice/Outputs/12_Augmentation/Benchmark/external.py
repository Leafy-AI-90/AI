"""Separate fixed external healthy validation. No model selection."""
from common import *
from eval_fixed import model
@torch.inference_mode()
def external():
 manifest=root/'Healthy/validation.csv'; rows=read(manifest)
 assert sha(manifest)=='48c35a768093329e90122329543c0f3a7076d34bab6cf2f973fb96c1335f56e3'
 assert len(rows)>0 and len(rows)==len({r['id'] for r in rows})==len({r['sha256'] for r in rows})
 used=set(r['sha'] for r in read(root/'Training/B/training.csv'))|set(r['sha256'] for r in read(root/'Training/E/healthy.csv'))
 assert all(r['sha256'] not in used and sha(out/r['photo'])==r['sha256'] for r in rows)
 choice=jsonfile(root/'selected.json')
 imgs=[read_image(out/r['photo'],'screen') for r in rows]
 def predict(pair,n):
  e,h=pair[:2];maps=[]
  for j in range(0,len(imgs),8):
   x=torch.stack([inp(im,n) for im in imgs[j:j+8]])
   maps.append(res(forward(e,h,x),128))
  return np.concatenate(maps)
 c=predict(model('res256'),256)
 oldmap=predict(readmodel(lock('A')[0]),512)
 sys.path.insert(0,str(root/'Training'));from paired import paired_mask
 rec=[]
 for t in arms:
  p=predict(readmodel(lock(t)[0]),512) if t!='A' else oldmap
  if t=='D':before=p
  for j,(r,im) in enumerate(zip(rows,imgs)):
   o=oldmap[j]
   outputs=decisions(o if t=='A' else p[j],o,c[j],im,128)
   if t=='E':outputs['de']=paired_mask(before[j],p[j],o,c[j],im,128)
   for m,q in outputs.items():
    size=int(policy.regions(q)[1][1:].max(initial=0))
    rec.append(dict(model=t+'_'+m,id=r['id'],source=r['source'],flag=int(size>=8),largest=size,pixels=int(q.sum())))
  print('External',t,flush=True)
 savecsv(here/'external_photos.csv',rec)
 def ids(k):return {r['id'] for r in rec if r['model']==k and r['flag']}
 baseline=ids('A_filtered');n=len(rows)
 results=[]
 for t in arms:
  for m in modes+(['de'] if t=='E' else []):
   k=t+'_'+m;pos=ids(k)
   results.append(dict(model=k,total=n,alerts=len(pos),frac=len(pos)/n,added=len(pos-baseline),removed=len(baseline-pos)))
 savecsv(here/'external.csv',results)
 assert choice==jsonfile(root/'selected.json')
 chosen=choice['model']+'_'+choice['mode']
 writejson(here/'external_run.json',dict(manifest_sha=sha(manifest),selected_before_scoring=chosen,n=n,decoder='screen'))
 body=['## Independent healthy-labelled photos','',f'{n} source-labelled photos remained after grouping. The selected {chosen} pipeline flagged {len(ids(chosen))}/{n}. The prior A_filtered pipeline flagged {len(baseline)}/{n}. This separate check used the locked models and rules after selection. It does not measure blast sensitivity or verify plant health. Shared plants, location and camera conditions may reduce the independent sample size.','', '| Model | Raw alerts | Filtered alerts |','|---|---:|---:|']
 for t in arms:body.append(f"| {t} | {len(ids(t+'_raw'))} | {len(ids(t+'_filtered'))} |")
 body+=['','The screen decoder used JPEG draft at 480 × 480 and preserved stored orientation. [Protocol](Healthy/Validation_protocol.md) · [Manifest](Healthy/validation.csv) · [All operating modes](Benchmark/external.csv) · [Per photo](Benchmark/external_photos.csv)']
 path=root/'README.md';base=path.read_text(encoding='utf8').split('## Independent healthy-labelled photos')[0]
 path.write_text(base.rstrip()+'\n\n'+'\n'.join(body)+'\n',encoding='utf8')
 print('\n'.join(body),flush=True)
if __name__=='__main__':external()

