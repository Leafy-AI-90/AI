"""Frozen implementation scoring against independently replayed controls."""
from control21 import *
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment
from collections import defaultdict
conn=np.ones((3,3),bool)
def code(name,digest):
 path=home/name/(name.lower()+'.py')
 assert sha(path)==digest.lower(),path
 sys.path.insert(0,str(path.parent))
 mod=ref.module('locked21_'+name,path)
 return mod
def check():
 original=jsonfile(dest/'control.json');assert original['identities']==sha(dest/'controls.csv')
 assert all(original[k]==v for k,v in lock_inputs().items())
def stage1(leaf_sha):
 check();t=time.monotonic();mod=code('Leaf',leaf_sha)
 out=[];summary=[]
 for g in ['benchmark','screen']:
  baseline=[r for r in read(dest/'controls.csv') if r['group']==g]
  records,load=s.data(g);ids=[q['id'] for q in records]
  assert ids==[r['id'] for r in baseline]
  path=ref.study/'Maps/A_screen.npy' if g=='screen' else outpath()
  meta=jsonfile(path.with_suffix('.json'))
  assert ids==meta['ids'] and meta['map_sha']==sha(path) and meta['hash']==s.lock('A')[1]
  a=np.load(path,mmap_mode='r')
  def one(j):
   r=baseline[j];im=None
   if int(r['flag']):
    im=load(records[j]);assert s.digest(im)==r['rgb_sha']
   vote=leaf(r['flag'],im,a[j],mod)
   return dict(**r,**vote)
  with ThreadPoolExecutor(3) as pool:out.extend(pool.map(one,range(len(ids))))
  print('Leaf',g,round(time.monotonic()-t,2),flush=True)
 savecsv(dest/'leaf_votes.csv',out)
 for lab in ['Healthy','Blast']:
  block=[r for r in out if r['group']=='screen' and r['label']==lab]
  print(lab,'eligible',sum(v['eligible'] for v in block),'vetoed',[r['id'] for r in block if r['veto']],flush=True)
 writejson(dest/'leaf_lock.json',dict(seconds=time.monotonic()-t,digest=leaf_sha,votes=sha(dest/'leaf_votes.csv')))
def outpath():return ref.study.parent/'15_Boundaries/Maps/A_benchmark.npy'
def leaf(f,im,a,mod):
 d=dict(veto=False,eligible=False,reason='inactive')
 if int(f):d=mod.assess(im,a,None,None,None,None)
 assert not d['veto'] or d['eligible']
 return dict(eligible=int(d['eligible']),veto=int(d['veto']),reason=d['reason'],score=d.get('score',''))
def extend(im,a,c,b,m,base,mod):
 if not s.flag(base[128]):return base,dict(eligible=0,reason='inactive')
 r=mod.refine(im,a,c,b,m,base[128].copy(),base[512].copy())
 pred={}
 for n in (128,512):
  p=r['mask'+str(n)]
  assert p.shape==(n,n) and p.dtype==bool and np.all(~base[n]|p)
  if n==128:assert s.flag(p)==1
  pred[n]=p
 return pred,dict(eligible=int(r['eligible']),reason=r['reason'])
def stage2(tiny_sha):
 check();t=time.monotonic();mod=code('Tiny',tiny_sha)
 ids,load,rows,a,c,b,m=source('benchmark')
 base={n:load_mask(primary,n)[1] for n in [128,512]};stacks={n:[] for n in base}
 votes=[]
 for j,uid in enumerate(ids):
  old={n:base[n][j] for n in base}
  pred,info=extend(load(j),a[j],c[j],b[j],m[j],old,mod)
  add={f'added{n}':int((pred[n]&~old[n]).sum()) for n in base}
  votes.append(dict(id=uid,**info,**add))
  for n in base:stacks[n].append(pred[n])
 for n in base:np.savez_compressed(root/f'Tiny_{n}.npz',ids=ids,pred=stacks[n])
 savecsv(dest/'tiny_votes.csv',votes)
 print('Tiny',sum(v['eligible'] for v in votes),'eligible',Counter((v['added128']>0,v['added512']>0) for v in votes))
 writejson(dest/'tiny_lock.json',dict(seconds=time.monotonic()-t,digest=tiny_sha,votes=sha(dest/'tiny_votes.csv'),masks=[sha(root/f'Tiny_{n}.npz') for n in base]))
def photo_votes(rows):
 out=[]
 for r in rows:
  base=int(r['flag']);v=int(r['veto'])
  assert v<=base
  out.append(dict(**r,joint_veto=base,Leaf=base-v,Tiny=base,Both=base-v))
 return out
def image_summary(rows,prefix=''):
 t=[];changes=[]
 for g,lab in sorted({(r['group'],r['label']) for r in rows}):
  qs=[r for r in rows if r['group']==g and r['label']==lab]
  for k in arms:
   hits={r['id'] for r in qs if r[k]};old={r['id'] for r in qs if r[primary]}
   t.append(dict(group=g,label=lab,model=k,n=len(qs),alerts=len(hits),rate=len(hits)/len(qs),prior=len(old),gained=len(hits-old),lost=len(old-hits),leaf_eligible=sum(int(r['eligible']) for r in qs),lost_ids='|'.join(sorted(old-hits)),new_ids='|'.join(sorted(hits-old))))
   for r in qs:
    if r[k]!=r[primary]:changes.append(dict(group=g,label=lab,id=r['id'],model=k,previous=r[primary],current=r[k],reason=r['reason']))
 savecsv(dest/(prefix+'summary.csv'),t)
 savecsv(dest/(prefix+'photos.csv'),rows)
 save(dest/(prefix+'photo_changes.csv'),changes,['group','label','id','model','previous','current','reason'])
 return t
def component_rows(y,p,base,n):
 a,ia=label(y,conn);b,ib=label(p,conn)
 table=np.bincount((a*(ib+1)+b).ravel(),minlength=(ia+1)*(ib+1)).reshape(ia+1,ib+1)
 areas=table.sum(1)[1:];pred=table.sum(0)[1:];overlap=table[1:,1:]
 iou=overlap/np.maximum(areas[:,None]+pred[None,:]-overlap,1)
 u,v=linear_sum_assignment(iou,maximize=True)
 match={int(z):int(r) for r,z in zip(u,v) if iou[r,z]>=.5}
 prev=np.bincount(b[base],minlength=ib+1)[1:]
 for j,area in enumerate(pred):
  target=match.get(j)
  yield dict(prediction=j+1,area=int(area),pred_tiny=int(area<=4*(n//128)**2),pred_small=int(area<32*(n//128)**2),matched=int(j in match),ref_id=(target+1 if target is not None else ''),ref_tiny=int(target is not None and areas[target]<=4*(n//128)**2),overlap=int(overlap[:,j].sum()),added_component=int(prev[j]==0),added_pixels=int(area-prev[j]),no_overlap=int(overlap[:,j].sum()==0))
def precision():
 d=s.ds();rr=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 items=[];metrics=[]
 for n in (128,512):
  pred={k:load_mask(k,n)[1] for k in arms}
  for j,r in enumerate(rr):
   y=np.asarray(d.pair(r)[1].resize((n,n),Image.Resampling.NEAREST))>127
   for k in arms:
    for v in component_rows(y,pred[k][j],pred[primary][j],n):
     items.append(dict(grid=n,id=r['id'],source=r['source'],label=r['label'],model=k,**v))
  for k in arms:
   block=[r for r in items if r['model']==k and r['grid']==n and r['label']=='Blast']
   metric=next(x for x in read(dest/'metrics.csv') if x['model']==k and int(x['grid'])==n)
   assert sum(x['matched'] for x in block)==int(metric['matched'])
   assert sum(x['ref_tiny'] for x in block)==int(metric['tiny'])
   for cat,key in [('tiny','pred_tiny'),('small','pred_small'),('all',None),('new','added_component')]:
    rows=[q for q in block if not key or q[key]]
    tp=sum(x['matched'] for x in rows)
    metrics.append(dict(grid=n,model=k,prediction_band=cat,proposals=len(rows),matches=tp,unmatched=len(rows)-tp,precision=(tp/len(rows) if rows else ''),matched_tiny=sum(x['ref_tiny'] for x in rows),no_overlap=sum(x['no_overlap'] for x in rows)))
 savecsv(dest/'predictions.csv',items);savecsv(dest/'precision.csv',metrics)
def finish():
 check();t=time.monotonic()
 for arm in ['Leaf','Tiny']:
  meta=jsonfile(dest/(arm.lower()+'_lock.json'))
  assert meta['digest'].lower()==sha(home/arm/(arm.lower()+'.py'))
  assert meta['votes']==sha(dest/(arm.lower()+'_votes.csv'))
 assert meta['masks']==[sha(root/f'Tiny_{n}.npz') for n in [128,512]]
 rows=photo_votes(read(dest/'leaf_votes.csv'))
 summary=image_summary(rows)
 bm=[r for r in rows if r['group']=='benchmark']
 for n in (128,512):
  ids,b=load_mask(primary,n)
  tinyids,tiny=load_mask('Tiny',n)
  assert ids==tinyids==[r['id'] for r in bm]
  keep=np.array([not int(r['veto']) for r in bm],bool)[:,None,None]
  for k,p in [('Leaf',b&keep),('Both',tiny&keep)]:
   if n==128:assert all(s.flag(x)==q[k] for x,q in zip(p,bm))
   np.savez_compressed(root/f'{k}_{n}.npz',ids=ids,pred=p)
 e=s.e;e.here=dest;e.names=arms;e.baseline=primary
 e.savecsv=lambda path,rows:save(path,rows,None if rows else ['model','grid','id','region','area','small','tiny','matched','touches','covered','best_iou','previous','change','prior_touches','split_change','prior_covered'])
 e.metrics();precision()
 prior=read(prev/'metrics.csv');m=read(dest/'metrics.csv');targets=read(dest/'targets.csv')
 def at(k,n):return next(r for r in m if r['model']==k and int(r['grid'])==n)
 retain=[]
 identities=[]
 sources={r['id']:r['source'] for r in s.data('benchmark')[0]}
 for n in [128,512]:
  baseline=at(primary,n)
  old=next(r for r in prior if r['model']==primary and int(r['grid'])==n)
  assert all(baseline[key]==old[key] for key in ['tp','fp','fn','small','tiny','matched','splits','merges','one','unmatched','edge_f1','pooled_iou'])
  for k in arms:
   refrows=[q for q in targets if int(q['grid'])==n and q['model']==k]
   for band in ('all','tiny','small','larger'):
    subset=[q for q in refrows if band=='all' or (band=='larger' and q['small']=='0') or q.get(band)=='1']
    retain.append(dict(grid=n,model=k,band=band,total=len(subset),prior=sum(int(x['previous']) for x in subset),current=sum(int(x['matched']) for x in subset),lost=sum(int(x['change'])<0 for x in subset),gained=sum(int(x['change'])>0 for x in subset)))
   for q in refrows:
    if int(q['change']):identities.append(dict(grid=n,model=k,id=q['id'],source=sources[q['id']],region=q['region'],area=q['area'],band='tiny' if q['tiny']=='1' else 'other small' if q['small']=='1' else 'larger',change='gained' if int(q['change'])>0 else 'lost'))
 savecsv(dest/'retention.csv',retain)
 save(dest/'identities.csv',identities,['grid','model','id','source','region','area','band','change'])
 decisions=[]
 for k in arms:
  screen={q['label']:q for q in summary if q['group']=='screen' and q['model']==k}
  goals=dict(fewer_healthy=screen['Healthy']['alerts']<108,blast_retained=(screen['Blast']['lost']==0),tiny128=int(at(k,128)['tiny'])>7,tiny512=int(at(k,512)['tiny'])>6,small_retained=all(int(at(k,n)['lost_small'])==0 for n in (128,512)))
  safe=dict(all_matches_retained=all(int(at(k,n)['lost_matches'])==0 for n in (128,512)),no_unmatched_growth=all(int(at(k,n)['unmatched'])<=int(at(primary,n)['unmatched']) for n in (128,512)),no_split_merge_growth=all(int(at(k,n)[key])<=int(at(primary,n)[key]) for key in ('splits','merges') for n in (128,512)),area_edges=all(float(at(k,n)[key])>=float(at(primary,n)[key]) for key in ('pooled_iou','edge_f1') for n in (128,512)),no_singletons=int(at(k,512)['one'])==0)
  decisions.append(dict(model=k,**goals,objectives=all(goals.values()),**safe,acceptance=all(goals.values()) and all(safe.values())))
  print(k,screen['Healthy']['alerts'],screen['Blast']['alerts'],[(at(k,n)['small'],at(k,n)['tiny'],at(k,n)['unmatched']) for n in [128,512]],decisions[-1])
 savecsv(dest/'checks.csv',decisions)
 writejson(dest/'decision.json',dict(primary='Both',checks=decisions,seconds=time.monotonic()-t,protocol=sha(dest/'protocol.md'),code=sha(Path(__file__)),results={x:sha(dest/x) for x in ['checks.csv','photos.csv','metrics.csv','identities.csv','targets.csv','summary.csv','predictions.csv']}))
def archive():
 check();decision=jsonfile(dest/'decision.json')
 for name,h in decision['results'].items():assert sha(dest/name)==h
 mod=code('Leaf',jsonfile(dest/'leaf_lock.json')['digest'])
 fusion,_=s.runner()
 rr=read(prev/'held_controls.csv')
 sources={q['id']:q for q in read(prev.parent/'Data/manifest.csv') if q['split']!='train'}
 assert len(rr)==len(sources)==28
 rows=[]
 for q in rr:
  uid=q['id'];photo=prev.parent/'Data'/sources[uid]['path']
  im=s.read_rgb(photo);assert sha(photo)==sources[uid]['sha256'] and s.digest(im)==q['rgb_sha']
  p=prev/'Cache'/(uid+'.npz');assert sha(p)==q['cache']
  with np.load(p) as z:a,c,b,m=[z[x] for x in 'acbm']
  old=ref.predict(im,a,c,b,m,fusion)
  assert old[primary]==int(q[primary])
  vote=leaf(q[primary],im,a,mod)
  rows.append(dict(group='archive',id=uid,label=q['label'],flag=int(q[primary]),cluster=q['group_id'],**vote))
 print(image_summary(photo_votes(rows),'archive_'))
if __name__=='__main__':
 if sys.argv[1]=='Leaf':stage1(sys.argv[2])
 elif sys.argv[1]=='Tiny':stage2(sys.argv[2])
 elif sys.argv[1]=='score':finish()
 elif sys.argv[1]=='archive':archive()
 else:raise ValueError(sys.argv)

