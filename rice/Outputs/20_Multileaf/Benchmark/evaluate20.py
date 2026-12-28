"""Blinded fixed evaluation of the locked verifier pair with identity checks."""
from replay20 import *
import hashlib,json,csv,itertools
from PIL import Image,ImageDraw,ImageFont
from collections import defaultdict
data_root=round20/'Data'
ledger=data_root/'manifest.csv'
train=round20/'Training'
arms=['control','multi','control16','multi16']
allnames=names+arms
protection='joint_veto'
review=dest/'Review'
def csvout(path,records,keys):
 with path.open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(records)
def flags(q):return [int(q[k]) for k in allnames]
def title(k):return dict(A_filtered='A',combined='Combined',joint_veto='Joint',control='Control',multi='Multi',control16='C16',multi16='M16')[k]
def check_data():
 assert sha(ledger)=='3c1f29b95d6e15ae346b40531860ae1eeed770ca08231b81e7d5e4e29af4c34a'
 rr=read(ledger)
 assert len(rr)==len({q['id'] for q in rr})==len({q['sha256'] for q in rr})
 seen=set();part={};d=defaultdict(set);labs=Counter()
 previous=study.parent/'18_Healthy_Review'
 blocked={q['sha256'] for q in read(previous/'manifest.csv')}|{q['sha256'] for q in read(study.parent/'19_Single_Leaf/Style_manifest.csv')}
 protected={q['sha'] for q in read(study/'Training/logs/roster.csv')}
 protected|={q['sha'] for q in s.data('benchmark')[0]}
 protected|={sha(study.parent/'02_Sources/JournalData'/q['path']) for q in s.data('screen')[0]}
 assert len(protected)==507+48+894
 hits={q['member'] for q in read(study.parent/'19_Single_Leaf/Exposure/matches.csv')}
 matched18={q['sha256'] for q in read(previous/'Audit/checks.csv') if q['status']!='pending'}
 same=0
 for q in rr:
  path=(data_root/q['path']).resolve();assert path.is_relative_to(data_root) and sha(path)==q['sha256']
  assert q['sha256'] not in blocked|protected and q['member'] not in hits
  assert q['split'] in {'train','eval_healthy','eval_blast'}
  assert ('blast' in q['label'].lower())==(q['split']=='eval_blast')
  assert q['group'];d[q['group']].add(q['split']);labs[q['split']]+=1
  same+=int(q['sha256'] in matched18)
 assert all(len(v)==1 for v in d.values())
 tally={k:len({q['group'] for q in rr if q['split']==k}) for k in labs}
 writejson(dest/'overlap.json',dict(manifest=sha(ledger),n=len(rr),counts=dict(labs),groups=tally,protected=len(protected),excluded_queues=len(blocked),exact_hits=0,matched_prior_training_members=0,also_present_in_18_quarantine=same))
 return rr
def held_controls():
 tick=time.monotonic()
 rr=[q for q in check_data() if q['split']!='train']
 proc=s.prepare();mod,net=s.runner()
 results=[];cache=dest/'Cache';cache.mkdir(exist_ok=True)
 for j in range(0,len(rr),4):
  block=rr[j:j+4]
  ims=[s.read_rgb(data_root/q['path']) for q in block]
  for q,im,a,c,b in zip(block,ims,*proc(ims),strict=True):
   m=s.new_map(im,a,c,net)
   preds=predict(im,a,c,b,m,mod)
   uid=q['id']
   assert Path(uid).name==uid
   path=cache/(uid+'.npz')
   np.savez(path,a=a,c=c,b=b,m=m)
   results.append(dict(group='archive',id=uid,label='Blast' if q['split']=='eval_blast' else 'Healthy',rgb_sha=s.digest(im),**preds,group_id=q['group'],cache=sha(path)))
  print('held',j+len(block),len(rr),round(time.monotonic()-tick,1),flush=True)
 if results:savecsv(dest/'held_controls.csv',results)
 writejson(dest/'held_replay.json',dict(seconds=time.monotonic()-tick,manifest=sha(ledger),n=len(rr)))
def image_row(im,a,q):
 thumb=im.copy();thumb.thumbnail((650,490),Image.Resampling.LANCZOS)
 rgb=np.array(thumb).copy()
 mask=Image.fromarray(((a>=.9)*255).astype('uint8')).resize(thumb.size,Image.Resampling.NEAREST)
 overlay=rgb.copy()
 pix=np.asarray(mask)>0
 overlay[pix]=(.25*rgb[pix]+.75*np.array([255,54,130])).astype('uint8')
 board=Image.new('RGB',(1380,660),'#f7f9f6');g=ImageDraw.Draw(board)
 def text(x,y,t,sz):g.text((x,y),t,font=ImageFont.truetype(os.environ['WINDIR']+'/Fonts/segoeuib.ttf',sz),fill='#194431')
 text(22,12,q['id']+'   /   '+q['group']+'   /   '+q['label'],24)
 text(22,55,'Full image',17);text(714,55,'Pink shows raw A at 0.90 before cleanup',17)
 board.paste(thumb,(344-thumb.width//2,335-thumb.height//2))
 board.paste(Image.fromarray(overlay),(1036-thumb.width//2,335-thumb.height//2))
 text(22,590,'     '.join(title(k)+'   '+('alert' if q[k] else 'clear') for k in allnames),20)
 text(22,625,'Guard   '+q['reason']+'      /      Control score   '+str(q['control_score'])+'      /      Multi score   '+str(q['multi_score']),16)
 p=review/f"{q['group']}_{len(list(review.glob(q['group']+'_*.jpg')))+1:03d}.jpg"
 p=review/(q['group']+'_'+q['id'].replace('/','_').replace('\\','_')+'.jpg')
 board.save(p,quality=94);return 'Review/'+p.name
def score():
 tic=time.monotonic()
 frozen=jsonfile(dest/'replayed.json')
 assert frozen['protocol']==sha(dest/'protocol.md') and frozen['controls']==sha(dest/'controls.csv')
 assert frozen['old_default']==sha(study/'selected.json') and frozen['model_locks']==s.record()
 assert frozen['veto']==sha(study/'Blind/veto.py')
 rr=check_data()
 assert sha(ledger)==jsonfile(dest/'held_replay.json')['manifest']
 review.mkdir(exist_ok=True)
 v=module('verifier20',train/'verifier.py');lock=jsonfile(train/'locked.json')
 assert lock['data']==sha(ledger) and lock['fit_code']==sha(train/'fit20.py') and lock['limit']==.25
 train_ids={q['id'] for q in rr if q['split']=='train'}
 assert {q['sha'] for q in read(train/'new.csv')}=={q['sha256'] for q in rr if q['split']=='train'}
 historical={q['id'] for q in read(study/'Training/logs/roster.csv') if q['role']=='fit'}
 assert len(historical)==439
 x=read(train/'control/exposure.csv');y=read(train/'multi/exposure.csv')
 assert len(x)==len(y)==16*454
 for a,b in zip(x,y,strict=True):
  if a['added']=='0':assert a==b
  else:
   assert a['id'] in historical and b['id'] in train_ids
   for key in ('epoch','slot','seed','kind','target','added','step','transform_seed','offset'):assert a[key]==b[key]
 for ep in range(1,17):
  assert {q['id'] for q in y if int(q['epoch'])==ep}==historical|train_ids
  assert {q['id'] for q in x if int(q['epoch'])==ep}==historical
 nets={}
 for k in arms:
  arm=k.removesuffix('16');model=v.load(arm);history=read(train/arm/'history.csv')
  assert len(history)==16 and int(min(history,key=lambda r:float(r['loss']))['epoch'])==lock[arm]['epoch']
  if k.endswith('16'):
   file=train/arm/'epochs/16.safetensors';assert sha(file)==history[-1]['sha256']
   model.load_state_dict(v.load_file(str(file)));model.eval()
  nets[k]=model
 writejson(dest/'training_checked.json',dict(exposures=len(x),paired_base=16*439,paired_alt=16*15,common=439,multi=454,selection={k:lock[k]['epoch'] for k in arms[:2]}))
 prior=read(dest/'controls.csv')
 if jsonfile(dest/'held_replay.json')['n']:prior+=read(dest/'held_controls.csv')
 out=[];paired=[];summary=[]
 for group in ['archive','benchmark','screen']:
  recent=[q for q in prior if q['group']==group]
  if not recent:continue
  if group=='archive':
   few={q['id']:q for q in rr}
  else:
   rr0,load=s.data(group);ids,*arrays=probabilities(group)
   assert ids==[q['id'] for q in recent]
  for j,row in enumerate(recent):
   uid=row['id'];q=dict(group=group,id=uid,label=row['label'],group_id=row.get('group_id',uid),**{k:int(row[k]) for k in names},control=0,multi=0,control16=0,multi16=0,reason='no alert',control_score='',multi_score='',control16_score='',multi16_score='',preview='')
   if group=='archive' or q[protection] or len(set(q[k] for k in names))>1:
    if group=='archive':
     path=dest/'Cache'/(uid+'.npz');assert sha(path)==row['cache']
     with np.load(path) as f:a,c,b,m=[f[k] for k in 'acbm']
     im=s.read_rgb(data_root/few[uid]['path'])
    else:
     im=load(rr0[j]);a,c,b,m=[arr[j] for arr in arrays]
    assert s.digest(im)==row['rgb_sha']
    if q[protection]:
     for k,model in nets.items():
      reject,why,p=v.inspect(im,a,c,model)
      assert bool(v.veto(im,a,c,b,m,None,model))==bool(reject)
      if k!='control':assert q['reason']==why
      q[k]=int(not reject);q['reason']=why;q[k+'_score']='' if p is None else p
    if group=='archive' or len(set(flags(q)))>1:q['preview']=image_row(im,a,q)
   out.append(q)
   if (j+1)%200==0:print(group,j+1,'elapsed',round(time.monotonic()-tic,1),flush=True)
  print(group,'rows',len(recent),flush=True)
 savecsv(dest/'photos.csv',out)
 changes=[q for q in out if len(set(flags(q)))>1]
 csvout(dest/'changed.csv',changes,out[0].keys())
 for group,lab in sorted({(q['group'],q['label']) for q in out}):
  cases=[q for q in out if (q['group'],q['label'])==(group,lab)]
  for k in allnames:
   active=[q for q in cases if q[k]]
   summary.append(dict(group=group,label=lab,method=k,n=len(cases),alerts=len(active),rate=len(active)/len(cases),clusters=len({q['group_id'] for q in cases}),flagged_clusters=len({q['group_id'] for q in active})))
   for ref in allnames[:-1]:
    if k==ref:continue
    new=[q['id'] for q in cases if q[k] and not q[ref]]
    lost=[q['id'] for q in cases if q[ref] and not q[k]]
    paired.append(dict(group=group,label=lab,baseline=ref,method=k,added=len(new),lost=len(lost),new_ids='|'.join(new),lost_ids='|'.join(lost)))
 savecsv(dest/'summary.csv',summary);savecsv(dest/'paired.csv',paired)
 for q in summary:
  if q['group']!='benchmark':print(q['group'],q['label'],q['method'],q['alerts'],q['n'],flush=True)
 sample=[q for q in out if q['group']=='benchmark']
 diffs=[]
 for n in [128,512]:
  with np.load(masks/f'joint_veto_{n}.npz') as f:ids=list(f['ids']);base=f['pred']
  assert ids==[q['id'] for q in sample]
  for k in arms:
   new=base.copy()
   for j,q in enumerate(sample):
    if q[protection] and not q[k]:new[j].fill(False)
    if n==128:assert s.flag(new[j])==q[k]
    diffs.append(dict(grid=n,method=k,id=q['id'],changed_pixels=int((new[j]!=base[j]).sum())))
   np.savez_compressed(masks/f'{k}_{n}.npz',ids=ids,pred=new)
 savecsv(dest/'mask_changes.csv',diffs)
 e=s.e;e.here=dest;e.names=[protection,'A_filtered','combined',*arms];e.baseline=protection;e.metrics()
 prev=read(blind/'metrics.csv')
 for q in read(dest/'metrics.csv'):
  if q['model'] in arms:continue
  old=next(t for t in prev if t['grid']==q['grid'] and t['model']==('extra_veto' if q['model']==protection else q['model']))
  for k in ('tp','fp','fn','small','tiny','matched','edge_f1','pooled_iou','one','unmatched','splits','merges'):assert q[k]==old[k]
 targets=read(dest/'targets.csv')
 keep=[];identity=[]
 for n in ('128','512'):
  bandrows=[q for q in targets if q['grid']==n]
  for band in ('all','small','tiny','larger'):
   subset=[q for q in bandrows if band=='all' or (band=='larger' and q['small']=='0') or q.get(band)=='1']
   hit={k:{(q['id'],q['region']) for q in subset if q['model']==k and q['matched']=='1'} for k in allnames}
   for ref,k in itertools.product(allnames[:-1],arms):
    if ref==k:continue
    keep.append(dict(grid=n,band=band,baseline=ref,model=k,n=len(subset)//len(allnames),prior=len(hit[ref]),current=len(hit[k]),lost=len(hit[ref]-hit[k]),gained=len(hit[k]-hit[ref])))
    if band=='all':
     for uid,part in sorted(hit[k]^hit[ref]):identity.append(dict(grid=n,baseline=ref,model=k,id=uid,region=part,change='lost' if (uid,part) in hit[ref] else 'gained'))
 savecsv(dest/'retention.csv',keep);csvout(dest/'identity_changes.csv',identity,['grid','baseline','model','id','region','change'])
 assert frozen['old_default']==sha(study/'selected.json') and jsonfile(train/'locked.json')==lock
 writejson(dest/'complete.json',dict(seconds=time.monotonic()-tic,code=sha(Path(__file__)),lock=sha(train/'locked.json'),protocol=sha(dest/'protocol.md'),manifest=sha(ledger),historical_default_sha256=frozen['old_default']))
if __name__=='__main__':
 with torch.inference_mode():
  for task in sys.argv[1:]:
   if task=='held':held_controls()
   elif task=='score':score()
   else:raise ValueError(task)
