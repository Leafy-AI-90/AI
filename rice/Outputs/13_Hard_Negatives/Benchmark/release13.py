from compare13 import *
from eval_fixed import model
def training_check():
 info=[];order=[]
 fit=read(root/'Training/cache/train.csv')
 for tag in ['HN','control']:
  path=training_paths[tag];log=path/'logs'
  hist=read(log/'history.csv')
  assert [int(r['epoch']) for r in hist]==list(range(1,9))
  for r in hist:
   score=float(r['iou'])-.5*float(r['brown'])-.1*int(r['lost_regions'])/int(r['prior_regions'])-.1*int(r['lost_alerts'])/int(r['prior_alerts'])
   assert abs(score-float(r['score']))<1e-7
   assert sha(path/'epochs'/f"epoch_{int(r['epoch']):02d}.safetensors")==r['hash']
  chosen=max(hist,key=lambda r:float(r['score']))
  meta=jsonfile(path/'locked.json')
  assert chosen['hash']==meta['hash']==lock(tag)[1]
  assert meta['initial']==lock('A')[1] and meta['train_seconds']>0 and meta['steps']==264 and meta['encoder_frozen']
  usage=read(log/'exposures.csv')
  assert len(usage)==8*391
  for i in range(1,9):
   assert {r['id'] for r in fit}=={r['id'] for r in usage if int(r['epoch'])==i}
  if tag=='HN':order=usage
  else:assert order==usage
  timings=[jsonfile(storage/f'{tag}_{g}.json') for g in ('benchmark','screen')]
  assert all(r['encoder_identical'] for r in timings)
  info.append(dict(arm=tag,epochs=8,selected=meta['epoch'],dev_score=meta['score'],dev_iou=meta['iou'],dev_brown=meta['brown'],lost_regions=meta['lost_regions'],lost_alerts=meta['lost_alerts'],updated_parameters=meta['trained_parameters'],training_s=meta['train_seconds'],inference_s=sum(r['model_seconds'] for r in timings),cache_and_inference_s=sum(r['elapsed'] for r in timings),scoring_s=jsonfile(here/tag/'verified.json')['seconds'],hash=chosen['hash']))
 mined=read(root/'Training/logs/mining.csv')
 neg={r['id']:r for r in fit if r['kind'] in ('Brownspot','Healthy')}
 assert len(mined)==8*len(neg)==1800
 for i in range(1,9):assert {r['id'] for r in mined if int(r['epoch'])==i}==set(neg)
 for m in mined:
  r=neg[m['id']]
  assert r['kind']==m['kind']
  n=512**2 if r['kind']=='Healthy' else int(r['mark_pixels'])
  assert int(m['pixel_count'])==max(1,min(2621,int(np.rint(np.float32(n)*np.float32(.01)))))
 save('training_review',info)
 print('training checks',info,flush=True)
 return info
@torch.inference_mode()
def edges(tag,mode):
 source=read(out/'09_Reviewed/Benchmark/res512_screen.csv')
 links={r['id']:out/'02_Sources/JournalData'/r['path'] for r in source}
 base=readmodel(lock('A')[0]);ctx=model('res256')
 student=base if tag in ('A','verifier') else readmodel(lock(tag)[0])
 selected=tag+'_'+mode
 rows=[r for r in read(here/tag/'screen.csv') if r['model']==selected]
 check=[r for r in rows if int(r['largest']) in (7,8) or int(r['change'])!=0]
 assert len(check)>0
 verified=[]
 for r in check:
  im=read_image(links[r['id']],'screen')
  def pred(pair,n):return forward(*pair[:2],inp(im,n)[None])[0,0].numpy()
  o=pred(base,512);c=pred(ctx,256);u=o if student is base else pred(student,512)
  z=outputs(tag,u,o,c,im,128)[mode]
  mask=label(z,np.ones((3,3)))[0]
  largest=int(np.bincount(mask.ravel())[1:].max(initial=0))
  verified.append(dict(model=selected,id=r['id'],label=r['label'],cached=int(r['largest']),single=largest,pixels=int(z.sum()),original_pixels=int(r['pixels']),agreement=int((largest>=8)==(int(r['flag'])==1))))
 save(selected+'_edge_check',verified)
 assert all(v['agreement'] for v in verified)
 print('boundary check',selected,len(verified),flush=True)
def selection():
 scope();training_check()
 rows,history,deltas=aggregate(arms)
 decision,others=choose(rows)
 for tag,mode in {('A','filtered'),('HN','verify'),('control','verify'),('verifier','components')}|{tuple(k.split('_',1)) for k in others}:verify(tag,mode)
 for tag,mode in [('A','filtered'),('HN','verify')]:edges(tag,mode)
 writejson(root/'selected.json',decision)
 writejson(here/'release_check.json',dict(primary='HN_verify',selected=decision,secondary_passes=others,recorded_before_external=True,protocol_sha=sha(here/'protocol.md'),decision_sha=sha(root/'selected.json')))
 return decision
@torch.inference_mode()
def external(tags=arms):
 d=jsonfile(here/'release_check.json')
 assert d['decision_sha']==sha(root/'selected.json')
 manifest=previous/'Healthy/validation.csv'
 assert sha(manifest)=='48c35a768093329e90122329543c0f3a7076d34bab6cf2f973fb96c1335f56e3'
 rows=read(manifest)
 assert len(rows)==23 and all(sha(out/r['photo'])==r['sha256'] for r in rows)
 images=[read_image(out/r['photo'],'screen') for r in rows]
 def prob(pair,n):
  b=torch.stack([inp(im,n) for im in images])
  return np.concatenate([res(forward(*pair[:2],x),128) for x in b.split(8)])
 o=prob(readmodel(lock('A')[0]),512);c=prob(model('res256'),256)
 results=[];summary=[]
 for t in tags:
  u=o if t in ('A','verifier') else prob(readmodel(lock(t)[0]),512)
  for j,(im,r) in enumerate(zip(images,rows)):
   for k,mask in outputs(t,u[j],o[j],c[j],im,128).items():
    largest=int(policy.regions(mask)[1][1:].max(initial=0))
    results.append(dict(model=t+'_'+k,id=r['id'],source=r['source'],largest=largest,flag=int(largest>=8)))
  for k in names(t):
   name=t+'_'+k;v=[r for r in results if r['model']==name]
   assert len(v)==23
   summary.append(dict(model=name,n=len(v),alerts=sum(r['flag'] for r in v)))
 assert all(r['alerts']==0 for r in summary if r['model'].startswith('A_'))
 assert sha(root/'selected.json')==d['decision_sha']
 save('external_healthy',summary);save('external_photos',results)
 print('external check',summary,flush=True)
def final_diagnostics():
 d=jsonfile(here/'release_check.json')
 assert d['decision_sha']==sha(root/'selected.json')
 tags=arms+['HN8','control8']
 for tag in tags[-2:]:
  verify(tag,'filtered');verify(tag,'verify')
 rows,_,_=aggregate(tags)
 for v in rows:
  if v['model'].split('_')[0] in tags[-2:] and int(v['passes']):verify(*v['model'].split('_',1))
 assert len(read(here/'comparison.csv'))==102
 external(tags)
 if __name__=='__main__':print('Diagnostics complete')
if __name__=='__main__':
 if '--wait' in sys.argv:
  end=time.monotonic()+1200
  while not (here/'control/verified.json').exists():
   assert time.monotonic()<end
   time.sleep(4)
  time.sleep(5)
 selection()
 if '--wait' in sys.argv:
  while not (here/'control8/verified.json').exists():
   assert time.monotonic()<end
   time.sleep(4)
 final_diagnostics()

