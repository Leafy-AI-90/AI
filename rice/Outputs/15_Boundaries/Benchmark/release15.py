"""Apply the frozen goals, independently of the external check."""
from evaluate15 import *
from eval_fixed import metrics as original_metrics
def save(name,rr):savecsv(here/(name+'.csv'),rr)
def total(k):
 screen=read(here/'screen.csv');allrows=read(here/'metrics.csv')
 d={(r['model'],r['label']):r for r in screen}
 m={(r['model'],r['grid']):r for r in allrows}
 a,b=m[k,'128'],m[k,'512'];x,y=m[baseline,'128'],m[baseline,'512']
 h=d[k,'Healthy'];z=d[k,'Blast']
 orig=all(int(r['lost_small'])==0 and int(r['lost_tiny'])==0 for r in (a,b))
 retained=orig and int(z['lost'])==0
 both=retained and int(h['flagged'])<115 and int(a['small'])>27 and int(b['small'])>23
 identical=not any(int(s[f]) for s in (h,z) for f in ('lost','added'))
 no_lost=all(int(v['lost_matches'])==0 for v in (a,b))
 stable=all(int(v['new_merges'])==0 for v in (a,b)) and int(b['merges'])<=int(y['merges'])
 overlap=all(float(v['pooled_iou'])>=float(w['pooled_iou']) for v,w in ((a,x),(b,y)))
 contours=all(float(v['edge_f1'])>float(w['edge_f1']) for v,w in ((a,x),(b,y)))
 compact=all(int(b[q])<=int(y[q]) for q in ('unmatched','splits')) and any(int(b[q])<int(y[q]) for q in ('unmatched','splits'))
 guards=int(b['one'])==0 and int(b['unmatched'])<=136
 structure=orig and guards and no_lost and stable and overlap and contours and compact
 summary=dict(model=k,small=a['small'],tiny=a['tiny'],healthy=h['flagged'],blast=z['flagged'],native_small=b['small'],native_tiny=b['tiny'],native_unmatched=b['unmatched'],singletons=b['one'],unmatched_128=a['unmatched'],iou=a['pooled_iou'],brown=a['brown'],native_iou=b['pooled_iou'],lost128=a['lost_small'],lost512=b['lost_small'],blast_lost=z['lost'],blast_added=z['added'],healthy_lost=h['lost'],healthy_added=h['added'],passes=int(both and structure),preserves_ids=int(retained),strict_goal=int(both),fragmentation_ok=int(guards),same_alerts=int(identical),all_matches_retained=int(no_lost),merges_safe=int(stable),overlap_safe=int(overlap),better_contours=int(contours),less_fragmentation=int(compact),segmentation_only=int(identical and structure))
 for side,r in [('128',a),('512',b)]:
  for q in ['splits','merges','holes','edge_precision','edge_recall','edge_f1','exact_f1','lost_matches','new_matches','lost_pixels','new_pixels','new_merges','lost_coverage']:summary[q+'_'+side]=r[q]
 return summary
def check():
 assert sha(here/'protocol.md')=='034c22754213b82babe025c04c0d06eeebd98fca38794383e7fbf912cc18fd3b'
 audit=[jsonfile(here/f'{g}_check.json') for g in ('benchmark','screen')]
 assert audit[0]['sha256']==audit[1]['sha256']
 for path in (root/'Refinement/refine.py',root/'Refinement/pigment.py',here/'protocol.md',out/'14_Encoder/Training/verification.py'):
  assert audit[0]['sha256'][path.name]==sha(path)
 for tag in ('B','A'):lock(tag)
 log=root/'Training/logs';fit=read(log/'train.csv')
 assert len(fit)==len({r['sha'] for r in fit})==477
 assert {r['sha'] for r in fit}=={r['sha'] for r in read(out/'14_Encoder/Training/FTplus/logs/train.csv')}
 assert sha(log/'train.csv')==jsonfile(root/'Training/settings.json')['train_manifest']
 exposures=read(log/'exposures.csv')
 assert len(exposures)==6*477
 for ep in range(1,7):
  assert {r['id'] for r in exposures if int(r['epoch'])==ep}=={r['id'] for r in fit}
 history=read(log/'history.csv');assert len(history)==6
 assert max(history,key=lambda r:float(r['score']))['hash']==lock('B')[1]
 assert jsonfile(prior/'scope.json')['cross_split_exact_hash_matches']==0
 d=ds();rr=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 images=[d.pair(r)[1] for r in rr];ids=[r['id'] for r in rr]
 scores=read(here/'metrics.csv');allrows=read(here/'targets.csv')
 flags=read(here/'photos.csv')
 previous={r['id'] for r in flags if r['model']==baseline and r['label']=='Blast' and r['flag']=='1'}
 assert len(previous)==452
 for t in names:
  hit={r['id'] for r in flags if r['model']==t and r['label']=='Blast' and r['flag']=='1'}
  z=next(r for r in read(here/'screen.csv') if r['model']==t and r['label']=='Blast')
  assert len(previous-hit)==int(z['lost']) and len(hit-previous)==int(z['added'])
  for n in (128,512):
   s=next(v for v in scores if v['model']==t and int(v['grid'])==n)
   parts=[r for r in allrows if r['model']==t and int(r['grid'])==n]
   old={(r['id'],r['region']) for r in parts if r['previous']=='1' and r['small']=='1'}
   new={(r['id'],r['region']) for r in parts if r['matched']=='1' and r['small']=='1'}
   assert len(old)==(27 if n==128 else 23) and len(old-new)==int(s['lost_small'])
   if t not in (baseline,'B_joint','B_full','A_full','B_filtered','B_protected'):continue
   stack=np.load(here/'Masks'/f'{t}_{n}.npz')
   assert list(stack['ids'])==ids
   checks=Counter()
   for j,(pred,truth) in enumerate(zip(stack['pred'],images)):
    if rr[j]['label']!='Blast':continue
    y=np.asarray(truth.resize((n,n),Image.Resampling.NEAREST))>127
    item,hits=original_metrics(y,pred,n)
    for field in ('tp','fp','fn','matched','regions'):checks[field]+=int(item[field])
    for h in hits:assert int(h['matched'])==int((ids[j],str(h['region'])) in new)
   assert all(checks[f]==int(s[f]) for f in checks)
 print('Identities, splits and metric controls verified',flush=True)
def combine():
 check()
 current=[total(k) for k in names]
 for r in current:print(r['model'],r['healthy'],r['blast'],r['small'],r['native_small'],r['splits_512'],r['merges_512'],r['native_unmatched'],round(float(r['edge_f1_512']),5),r['segmentation_only'],flush=True)
 save('current',current)
 history=read(prior/'comparison.csv')+read(prior/'control2/comparison.csv')
 assert len(history)==125
 prior_by={r['model']:r for r in history}
 for k in (baseline,'A_raw'):
  now=next(r for r in current if r['model']==k)
  for x in list(now)[1:13]:assert float(now[x])==float(prior_by[k][x]),(k,x)
 table=[{k:r.get(k,'') for k in current[0]} for r in history]
 for r in current:
  if r['model'] in ('A_raw',baseline):
   table[next(i for i,t in enumerate(table) if t['model']==r['model'])]=r
  else:table.append(dict(r,model='boundary15_'+r['model']))
 assert len(table)==len({r['model'] for r in table})==142
 save('comparison',table)
 r=next(r for r in current if r['model']=='B_joint')
 decision=dict(model='B',mode='joint') if r['passes'] else dict(model='A',mode='filtered')
 writejson(root/'selected.json',decision)
 writejson(here/'selection_check.json',dict(primary='B_joint',selected=decision,segmentation_candidates=[v['model'] for v in current if v['segmentation_only']],strict_passes=[v['model'] for v in current if v['passes']],pre_external_sha=sha(root/'selected.json')))
@torch.inference_mode()
def external():
 selection=jsonfile(here/'selection_check.json')
 assert selection['pre_external_sha']==sha(root/'selected.json')
 manifest=previous/'Healthy/validation.csv'
 assert sha(manifest)=='48c35a768093329e90122329543c0f3a7076d34bab6cf2f973fb96c1335f56e3'
 rr=read(manifest);assert len(rr)==23
 a=readmodel(lock('A')[0]);b=readmodel(lock('B')[0]);c=model('res256')
 records=[]
 for j in range(0,len(rr),8):
  batch=rr[j:j+8];ims=[read_image(out/r['photo'],'screen') for r in batch]
  x=torch.stack([inp(im,512) for im in ims]);y=torch.stack([inp(im,256) for im in ims])
  def prob(net,images):return forward(*net[:2],images)[:,0].numpy()
  u=prob(a,x);v=prob(b,x);w=prob(c,y)
  for i,im in enumerate(ims):
   for key,p in predict(im,u[i],w[i],v[i],128).items():
    largest=int(policy.regions(p)[1][1:].max(initial=0))
    records.append(dict(model=key,id=batch[i]['id'],flag=int(largest>=8),largest=largest))
 save('external_photos',records)
 summary=[dict(model=k,n=23,alerts=sum(r['flag'] for r in records if r['model']==k)) for k in names]
 assert not next(r for r in summary if r['model']==baseline)['alerts']
 save('external',summary)
 print('External check',summary,flush=True)
if __name__=='__main__':combine();external()

