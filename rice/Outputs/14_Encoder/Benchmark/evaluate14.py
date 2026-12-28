"""Independent full-cohort and identity scoring against the locked A system."""
from core14 import *
def names(tag):
 if tag=='control2':return ['filtered','dual']
 return {'A':['raw','filtered']}.get(tag,['raw','filtered','suppress','recover','dual'])
def outputs(tag,u,o,c,im,side):
 if tag=='A':return {'raw':policy.project(o,side)>=.90,'filtered':filtered(o,c,im,side)[0]}
 from verification import verification
 ans=verification(u,o,c,im,side)
 assert set(ans)==set(names('FT'))
 assert np.array_equal(ans['raw'],policy.project(u,side)>=.90)
 assert np.array_equal(ans['filtered'],filtered(u,c,im,side)[0])
 base=filtered(o,c,im,side)[0]
 assert not (base&~ans['recover']).any() and not (ans['suppress']&~base).any()
 assert np.array_equal(ans['dual'],ans['recover']) or not ans['dual'].any()
 if side==128:
  assert alert(ans['recover'])==alert(base)
  assert alert(ans['dual'])==alert(ans['suppress'])
 return {k:ans[k] for k in names(tag)}
def policyfile(tag):
 if tag=='A':return out/'11_Suppression/Engine/infer.py'
 return root/'Training/verification.py'
def evaluate(tag):
 started=time.monotonic();source=policyfile(tag);digest=sha(source)
 active_modes=names(tag);folder=here/tag
 def score_modes(j,u,o,context,im,side):
  return outputs(tag,u[j],u[j] if tag=='A' else o,context,im,side)
 print('Scoring',tag,flush=True)
 weight,h=lock(tag)
 folder.mkdir(exist_ok=True)
 ids,x,c=r11.maps('screen');u=new_maps(tag,'screen')
 scrdata=read(out/'09_Reviewed/Benchmark/res512_screen.csv')
 assert [r['id'] for r in scrdata]==ids
 oldscr={r['id']:r for r in read(old/'per_screen.csv') if r['method']==reference}
 assert len(oldscr)==894
 scr=[];pairs=[];detail=[];summary=[];frags=[];rows=[]
 for j,r in enumerate(scrdata):
  k=ids[j];ref=oldscr[k]
  im=read_image(out/'02_Sources/JournalData'/r['path'],'screen')
  o=x[j];pred=score_modes(j,u,o,c[j],im,128)
  assert r['source_label']==ref['label']
  for mode,p in pred.items():
   largest=int(policy.regions(p)[1][1:].max(initial=0));f=int(largest>=8)
   assert p.dtype==bool and p.shape==(128,128)
   if tag=='A' and mode in ('raw','filtered'):
    prior=r if mode=='raw' else ref
    assert [f,largest,int(p.sum())]==[int(prior[t]) for t in ['flag','largest','area' if mode=='raw' else 'pixels']],k
   scr.append(dict(model=tag+'_'+mode,id=k,label=ref['label'],flag=f,previous=int(ref['flag']),change=f-int(ref['flag']),largest=largest,pixels=int(p.sum())))
  if j%300==0:print('Screen',tag,j,flush=True)
 savecsv(folder/'screen.csv',scr)
 ids,x,c=r11.maps('benchmark');u=new_maps(tag,'benchmark')
 d=ds();br=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 assert ids==[r['id'] for r in br] and len(ids)==48
 priormatches={(int(r['grid']),r['id'],int(r['region'])):int(r[reference]) for r in read(old/'paired_regions.csv')}
 xy=[d.pair(r) for r in br]
 for n in (128,512):
  masks={k:[] for k in active_modes};unmatched={k:[] for k in active_modes}
  oldz=np.load(old/(reference+'_'+str(n)+'.npz'))
  rawz=np.load(out/'09_Reviewed'/'Benchmark'/('res512_'+str(n)+'.npz'))
  assert ids==list(oldz['ids'])==list(rawz['ids'])
  prior=oldz['pred'];priorraw=rawz['pred']
  for j,(r,(im,mask)) in enumerate(zip(br,xy)):
   k=ids[j];gt=np.array(mask.resize((n,n),Image.Resampling.NEAREST))>127
   o=x[j];pred=score_modes(j,u,o,c[j],im,n)
   if tag=='A':
    assert np.array_equal(pred['filtered'],prior[j]),(k,n,'filter')
    assert np.array_equal(pred['raw'],priorraw[j]),(k,n,'raw')
   cache={}
   for mode,p in pred.items():
    name=tag+'_'+mode;masks[mode].append(p)
    code=hashlib.sha256(p.tobytes()).digest()
    if code not in cache:cache[code]=r11.score(gt,p,n)
    rec,target,frag=cache[code]
    detail.append(dict(model=name,grid=n,id=k,label=r['label'],role=r['role'],removed=int((prior[j]&~p).sum()),added=int((p&~prior[j]).sum()),**rec))
    if r['label']=='Blast':
     unmatched[mode]+=frag
     for region,(area,hit) in target.items():
      previous=priormatches[n,k,region]
      pairs.append(dict(model=name,grid=n,id=k,region=region,area=area,tiny=int(area<=4*(n/128)**2),matched=hit,previous=previous,change=hit-previous))
      if tag=='A' and mode=='filtered':assert previous==hit
  for mode in active_modes:
   name=tag+'_'+mode;rr=[r for r in detail if r['model']==name and r['grid']==n]
   st=r11.summarize(rr);summary.append(st)
   assert st['total_small']==(116 if n==128 else 133)
   a=unmatched[mode];worst=max((r for r in rr if r['label']=='Blast'),key=lambda r:r['unmatched'])
   frags.append(dict(tag=name,grid=n,total=len(a),one=a.count(1),four_or_fewer=sum(v<=4 for v in a),median=float(np.median(a)) if a else 0,most=worst['id'],peak=worst['unmatched']))
   np.savez_compressed(folder/(mode+'_'+str(n)+'.npz'),ids=ids,pred=np.stack(masks[mode]))
 savecsv(folder/'regions.csv',pairs);savecsv(folder/'photos.csv',detail);savecsv(folder/'scores.csv',summary);savecsv(folder/'fragments.csv',frags)
 for mode in active_modes:
  name=tag+'_'+mode
  scores={r['grid']:r for r in summary if r['model']==name}
  a=scores[128];b=scores[512]
  row=dict(model=name,small=a['small'],tiny=a['tiny'],healthy=0,blast=0,native_small=b['small'],native_tiny=b['tiny'],native_unmatched=b['unmatched'],singletons=next(v['one'] for v in frags if v['tag']==name and v['grid']==512),unmatched_128=a['unmatched'],iou=a['pooled_iou'],brown=a['brown'],native_iou=b['pooled_iou'])
  for n in [128,512]:
   pr=[r for r in pairs if r['model']==name and r['grid']==n]
   assert sum(r['previous'] for r in pr)==(27 if n==128 else 23)
   row['lost'+str(n)]=sum(r['change']==-1 for r in pr)
  for lab in ['Blast','Healthy']:
   p=[r for r in scr if r['model']==name and r['label']==lab]
   assert len(p)==(474 if lab=='Blast' else 420) and sum(r['previous'] for r in p)==(452 if lab=='Blast' else 115)
   row[lab.lower()]=sum(r['flag'] for r in p)
   row[lab.lower()+'_lost']=sum(r['change']==-1 for r in p)
   row[lab.lower()+'_added']=sum(r['change']==1 for r in p)
  kept=row['blast_lost']==0 and row['lost128']==0 and row['lost512']==0
  improves=kept and row['healthy']<=115 and (row['healthy']<115 or row['small']>27 or row['native_small']>23)
  strict=kept and row['healthy']<115 and row['small']>27 and row['native_small']>23
  fragments_ok=row['native_unmatched']<=136 and row['singletons']==0
  row.update(passes=int(strict and fragments_ok),preserves_ids=int(kept),gain_without_tradeoff=int(improves),strict_goal=int(strict),fragmentation_ok=int(fragments_ok))
  rows.append(row)
  print(name,*[row[k] for k in ('healthy','blast','blast_lost','small','lost128','native_small','lost512','native_unmatched','singletons','passes')],flush=True)
  if tag=='A' and mode in ('raw','filtered'):
   ref=next(r for r in read(old/'comparison.csv') if r['model']==('res512' if mode=='raw' else reference))
   for k in list(row)[1:13]:assert float(ref[k])==float(row[k]),(k,ref[k],row[k])
 savecsv(folder/'comparison.csv',rows)
 assert digest==sha(source)
 writejson(folder/'verified.json',dict(model=tag,hash=h,policy_sha=digest,seconds=time.monotonic()-started,benchmark=48,screen=894,verified=True))
if __name__=='__main__':
 for tag in sys.argv[1:]:evaluate(tag)


