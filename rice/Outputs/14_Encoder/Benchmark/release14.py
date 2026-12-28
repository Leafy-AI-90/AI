"""Release-gate verification. All selection occurs before external scoring."""
from compare14 import *
from eval_fixed import model
def training_check(include_extra=False):
 train=read(root/'Training/logs/train.csv')
 base=readmodel(lock('A')[0])
 info=[];same=None
 for tag in ['FT','control']+(optional if include_extra else []):
  extra=tag in optional
  if tag=='FTplus':same=None
  from_tag=tag.removesuffix('plus') if extra else 'A'
  base=readmodel(lock(from_tag)[0])
  d=training_paths[tag];hist=read(d/'logs/history.csv')
  cfg=jsonfile(d/'settings.json');meta=jsonfile(d/'locked.json');initial=jsonfile(d/'logs/initial.json')
  assert meta['initial']==lock(from_tag)[1] and cfg['baseline_sha']==lock('A')[1]
  if extra:
   train=read(d/'logs/train.csv')
   assert len(train)==477 and {r['sha'] for r in train}=={v['sha'] for v in read(root/'Training/logs/train.csv')}|{r['sha256'] for r in read(root/'Healthy/train_extra.csv')}
   assert cfg['seed']==2407
  else:assert cfg['seed']==1407
  current_manifest=d/'logs/train.csv' if extra else root/'Training/logs/train.csv'
  assert cfg['new_data_sha']==sha(root/'Healthy'/('train_extra.csv' if extra else 'train.csv')) and cfg['input_manifest_sha']==sha(current_manifest)
  assert [int(v['epoch']) for v in hist]==([1] if extra else [1,2,3])
  if not extra:assert initial['small']==9 and initial['total_small']==21 and initial['alerted']==13
  for r in hist:
   score=float(r['iou'])-.5*float(r['brown'])+.15*int(r['small'])/int(r['total_small'])-.2*int(r['lost_alerts'])/13-.1*int(r['lost_small'])/9
   assert abs(score-float(r['score']))<1e-7
   assert sha(d/'epochs'/f"epoch_{int(r['epoch']):02d}.safetensors")==r['hash']
  chosen=max(hist,key=lambda r:float(r['score']))
  assert lock(tag)[1]==chosen['hash'] and int(chosen['epoch'])==meta['epoch']
  log=read(d/'logs/exposures.csv')
  assert len(log)==len(hist)*len(train)==meta['total_exposures']
  for ep in (['1'] if extra else ['1','2','3']):assert {v['id'] for v in log if v['epoch']==ep}=={v['id'] for v in train}
  if same is None:same=log
  else:assert same==log
  ref=readmodel(lock(tag)[0])
  stage_changed=[0]*4
  for k,v in ref[0].named_parameters():
   if not torch.equal(v,base[0].state_dict()[k]):stage_changed[int(k.split('.')[2])]+=1
  assert all((n>0)==tag.startswith('FT') for n in stage_changed)
  assert any(not torch.equal(v,base[1].state_dict()[k]) for k,v in ref[1].named_parameters())
  timings=[jsonfile(storage/f'{tag}_{g}.json') for g in ('benchmark','screen')]
  info.append(dict(arm=tag,photos=len(train),epochs=len(hist),chosen=meta['epoch'],dev_iou=chosen['iou'],dev_brown=chosen['brown'],dev_score=chosen['score'],dev_small=chosen['small'],dev_lost_small=chosen['lost_small'],dev_alerts=chosen['alerted'],dev_lost_alerts=chosen['lost_alerts'],train_seconds=meta['total_seconds'],trainable=cfg['trainable'],exposures=len(log),unique_transforms=len({v['pixel_hash'] for v in log}),changed_per_stage=stage_changed,forward_seconds=sum(v['model_seconds'] for v in timings),elapsed=sum(v['elapsed'] for v in timings),sha=chosen['hash']))
 save('training_review',info)
 print('Training verified',info,flush=True)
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
 assert sha(here/'protocol.md')=='de58708aef3f102385dd323796bc616c28068240178f88f8beb75de0f481d862'
 scope();training_check()
 rows,history,deltas=aggregate(arms)
 decision,others=choose(rows)
 for tag,mode in {('A','filtered'),('FT','dual'),('control','dual'),('FT','filtered'),('control','filtered')}|{tuple(k.split('_',1)) for k in others}:verify(tag,mode)
 for tag,mode in [('A','filtered'),('FT','dual')]:edges(tag,mode)
 writejson(root/'selected.json',decision)
 writejson(here/'release_check.json',dict(primary='FT_dual',selected=decision,secondary_passes=others,recorded_before_external=True,protocol_sha=sha(here/'protocol.md'),decision_sha=sha(root/'selected.json')))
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
def supplement():
 assert sha(here/'secondary.md')=='5ecf61632620f3d205e5579e3aa12a5de8f25832be65bd6aa735fd37b82693f8'
 original=sha(root/'selected.json')
 assert original==jsonfile(here/'release_check.json')['decision_sha']
 training_check(True)
 rows,hist,deltas=aggregate(arms+optional)
 for t in optional:
  for k in names(t):verify(t,k)
 assert len(read(here/'comparison.csv'))==123
 external(arms+optional)
 assert sha(root/'selected.json')==original
 print('Supplement complete',flush=True)
if __name__=='__main__':
 if '--secondary' not in sys.argv:selection()
 if '--primary' not in sys.argv:supplement()

