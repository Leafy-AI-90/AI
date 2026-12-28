from metrics15 import *
import importlib
baseline='A_filtered'
variants=['bridge','edges','recover','full','suppress','joint','free']
names=[baseline,'A_raw','B_raw','B_filtered','B_protected']+[t+'_'+v for t in ('A','B') for v in variants]
def predict(im,a,c,new,side):
 import refine
 sys.path.insert(0,str(out/'14_Encoder/Training')) if str(out/'14_Encoder/Training') not in sys.path else None
 from verification import verification
 q=verification(new,a,c,im,side)
 result={baseline:filtered(a,c,im,side)[0],'A_raw':policy.project(a,side)>=.90,'B_raw':q['raw'],'B_filtered':q['filtered'],'B_protected':q['dual']}
 for t,u in [('A',None),('B',new)]:
  v=refine.variants(im,a,c,new=u,side=side)
  assert set(v)==set(variants)
  for key,mask in v.items():result[t+'_'+key]=mask
 for k,v in result.items():assert v.dtype==bool and v.shape==(side,side),k
 return result
def screening():
 ids,a,c,b=maps('screen')
 rr=read(out/'09_Reviewed/Benchmark/res512_screen.csv')
 oldflags={r['id']:r for r in read(prior/'A/screen.csv') if r['model']==baseline}
 assert ids==[r['id'] for r in rr] and len(ids)==894
 records=[];start=time.monotonic()
 for j,r in enumerate(rr):
  uid=ids[j];prev=oldflags[uid]
  im=read_image(out/'02_Sources/JournalData'/r['path'],'screen')
  results=predict(im,a[j],c[j],b[j],128)
  counts={}
  for k,p in results.items():
   h=hashlib.sha256(p.tobytes()).digest()
   if h not in counts:
    lab,_=label(p,conn);counts[h]=(int(np.bincount(lab.ravel())[1:].max(initial=0)),int(p.sum()))
   largest,pixels=counts[h];flag=int(largest>=8)
   if k==baseline:assert [largest,pixels,flag]==[int(prev[q]) for q in ('largest','pixels','flag')],uid
   records.append(dict(model=k,id=uid,label=r['source_label'],flag=flag,previous=int(prev['flag']),change=flag-int(prev['flag']),largest=largest,pixels=pixels))
  if j%150==0:print('screen',j,round(time.monotonic()-start,1),flush=True)
 savecsv(here/'photos.csv',records)
 changes=[r for r in records if r['change']]
 if changes:savecsv(here/'photo_changes.csv',changes)
 summary=[]
 for k in names:
  for lab in ['Blast','Healthy']:
   rr=[r for r in records if r['model']==k and r['label']==lab]
   previous=sum(v['previous'] for v in rr);lost=sum(v['change']==-1 for v in rr);new=sum(v['change']==1 for v in rr)
   assert previous==(452 if lab=='Blast' else 115) and len(rr)==(474 if lab=='Blast' else 420)
   summary.append(dict(model=k,label=lab,n=len(rr),flagged=previous-lost+new,lost=lost,added=new))
 savecsv(here/'screen.csv',summary)
 print('screen totals',[(r['model'],r['label'],r['flagged']) for r in summary],flush=True)
def masks():
 ids,a,c,b=maps('benchmark')
 d=ds();rr=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 assert ids==[r['id'] for r in rr] and len(ids)==48
 xy=[d.pair(r) for r in rr]
 for n in (128,512):
  start=time.monotonic();masks={k:[] for k in names}
  z=np.load(prior/'A'/f'filtered_{n}.npz');assert list(z['ids'])==ids
  for j,(im,truth) in enumerate(xy):
   results=predict(im,a[j],c[j],b[j],n)
   assert np.array_equal(z['pred'][j],results[baseline])
   for k,p in results.items():masks[k].append(p)
  for k in names:np.savez_compressed(here/'Masks'/f'{k}_{n}.npz',ids=ids,pred=masks[k])
  print('masks generated',n,round(time.monotonic()-start,1),flush=True)
def metrics():
 selfcheck()
 d=ds();rr=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 ids=[r['id'] for r in rr];xy=[d.pair(r) for r in rr]
 detail=[];targets=[];summ=[];merges=[];fragment=[]
 for n in (128,512):
  start=time.monotonic()
  masks={k:np.load(here/'Masks'/f'{k}_{n}.npz')['pred'] for k in names}
  seg={k:[] for k in names}
  for j,((im,t),r) in enumerate(zip(xy,rr)):
   y=np.asarray(t.resize((n,n),Image.Resampling.NEAREST))>127
   uid=ids[j];cache={};base=masks[baseline][j]
   for k in names:
    p=masks[k][j];key=hashlib.sha256(p.tobytes()).digest()
    if key not in cache:cache[key]=measure(y,p,n)
    rec,parts,pairs,frag=cache[key]
    if k==baseline:original=parts;oldpairs=pairs
    q=dict(model=k,grid=n,id=uid,label=r['label'],role=r['role'],**rec,lost_pixels=int((y&base&~p).sum()),new_pixels=int((y&~base&p).sum()),extra_removed=int((~y&base&~p).sum()),extra_added=int((~y&~base&p).sum()),new_merges=len(pairs-oldpairs),lost_matches=0,new_matches=0,lost_small=0,lost_tiny=0,new_splits=0,resolved_splits=0,lost_coverage=0)
    if r['label']=='Blast':
     seg[k]+=frag
     for u,v in zip(original,parts,strict=True):
      assert v['area']==u['area']
      change=v['matched']-u['matched'];split=int(v['touches']>=2)-int(u['touches']>=2)
      q['lost_matches']+=int(change<0);q['new_matches']+=int(change>0)
      q['lost_small']+=v['small']*int(change<0);q['lost_tiny']+=v['tiny']*int(change<0)
      q['new_splits']+=int(split==1);q['resolved_splits']+=int(split==-1)
      q['lost_coverage']+=int(u['covered']>0 and v['covered']==0)
      targets.append(dict(model=k,grid=n,id=uid,**v,previous=u['matched'],change=change,prior_touches=u['touches'],split_change=split,prior_covered=u['covered']))
     for u,v in sorted(pairs|oldpairs):merges.append(dict(model=k,grid=n,id=uid,first=u,second=v,previous=int((u,v) in oldpairs),current=int((u,v) in pairs)))
    detail.append(q)
  for k in names:
   block=[r for r in detail if r['model']==k and r['grid']==n];s=pool(block);summ.append(s)
   assert s['total_small']==(116 if n==128 else 133)
   worst=max([v for v in block if v['label']=='Blast'],key=lambda v:v['unmatched'])
   a=seg[k];fragment.append(dict(tag=k,grid=n,total=len(a),one=a.count(1),four_or_fewer=sum(v<=4 for v in a),median=float(np.median(a)) if a else 0.,most=worst['id'],peak=worst['unmatched']))
   print(k,n,'split',s['splits'],'merge',s['merges'],'small',s['small'],'unmatched',s['unmatched'],'bf',round(s['edge_f1'],5),flush=True)
  print('scored',n,round(time.monotonic()-start,2),flush=True)
 savecsv(here/'metrics.csv',summ);savecsv(here/'per_image.csv',detail);savecsv(here/'targets.csv',targets)
 savecsv(here/'fragments.csv',fragment)
 if merges:savecsv(here/'merge_pairs.csv',merges)
 savecsv(here/'target_changes.csv',[r for r in targets if r['change'] or r['split_change'] or (r['covered']==0 and r['prior_covered']>0)])
if __name__=='__main__':
 (here/'Masks').mkdir(exist_ok=True)
 for fn in sys.argv[1:]:
  assert fn in ('masks','metrics','screening')
  globals()[fn]()

