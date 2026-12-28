"""Independent matched scoring with identical native decoding for all methods."""
from anchors import *
import multiscale
from importlib import import_module
from collections import defaultdict,Counter
def candidate_lock():
 meta=jsonfile(root/'Training/locked.json')
 assert meta['hash']==sha(root/'Training/model.safetensors') and meta['threshold']==.90
 return meta['hash']
def record():
 frozen=jsonfile(root/'Fusion/frozen.json')
 for k,v in frozen['sha256'].items():assert sha(root/'Fusion'/k)==v,k
 return {str(p.relative_to(root)):sha(p) for p in [here/'native.py',here/'protocol.md',root/'Training/multiscale.py',root/'Training/locked.json',root/'Fusion/frozen.json',here/'score17.py',here/'anchors.py']}
def runner():
 mod=import_module('fusion')
 assert candidate_lock()
 for k,h in jsonfile(prior/'Independent/lock.json').items(): assert sha(prior/'Independent'/k)==h,k
 return mod,multiscale.load()
def flags(mod,im,a,c,b,new):
 rs=mod.screen_flags(im,a,c,b,new)
 assert set(rs)==set(fusion_names),list(rs)
 assert all(isinstance(f,(bool,int,np.bool_,np.integer)) and f in (0,1) for f in rs.values())
 return {k:int(v) for k,v in rs.items()}
def direct(im,m,c,n):
 return dict(M_raw=policy.project(m,n)>=.90,M_filtered=filtered(m,c,im,n)[0])
def full(mod,im,a,c,b,m,n,z=None):
 res=mod.variants(im,a,c,b,m,side=n,zoom=z)
 assert set(res)==set(fusion_names),list(res)
 assert all(v.shape==(n,n) and v.dtype==bool for v in res.values())
 return res
def new_map(im,a,c,net):
 m=multiscale.predict(im,a,c,net)
 assert m.shape==(512,512) and m.dtype==np.float32 and m.min()>=0 and m.max()<=1
 return m
def job(group):
 tic=time.monotonic()
 start=record()
 assert jsonfile(here/'anchors.json')['protocol']==sha(here/'protocol.md')
 mod,net=runner()
 ids,a,c,b=openmaps(group);rr,load=data(group)
 new_path=cache/f'M_{group}.npy'
 source=candidate_lock()
 if new_path.exists() and new_path.with_suffix('.json').exists():
  d=jsonfile(new_path.with_suffix('.json'))
  assert d['ids']==ids and d['hash']==source and d['map_sha']==sha(new_path) and d['code']==sha(root/'Training/multiscale.py')
  stored=np.load(new_path,mmap_mode='r');reuse=True
 else:
  stored=np.lib.format.open_memmap(new_path.with_suffix('.part'),mode='w+',dtype='float32',shape=(len(rr),512,512));reuse=False
 validation=[];control=read(here/'inputs.csv')
 coverage={r['id']:r for r in control if r['group']==group}
 nchecks=Counter()
 if group=='benchmark':
  zpath=old/'Augmentation/Maps/zoom_benchmark.npy'
  zm=jsonfile(zpath.with_suffix('.json'))
  assert zm['hash']==lock('A')[1] and zm['ids']==ids and zm['map_sha']==sha(zpath)
  zoom=np.load(zpath,mmap_mode='r')
  stacks={n:{k:[] for k in extra} for n in (128,512)}
 else:
  anchors_by_id={(r['id'],r['model']):r for r in read(here/'controls.csv')}
  rows=[]
 for j,item in enumerate(rr):
  im=load(item);uid=ids[j]
  x,y,z=a[j],c[j],b[j]
  if not reuse:stored[j]=new_map(im,x,y,net)
  m=stored[j]
  gate=flags(mod,im,x,y,z,m)
  base=coverage[uid];eligible=min(im.size)>=1024
  assert int(base['eligible'])==int(eligible)
  if group=='benchmark':
   for n in (128,512):
    res=full(mod,im,x,y,z,m,n,zoom[j] if eligible else None)
    if n==128:
     for k in fusion_names:
      assert flag(res[k])==gate[k],(uid,k)
      validation.append(dict(id=uid,eligible=int(eligible),model=k,flag=gate[k],largest=component(res[k])))
    res.update(direct(im,m,y,n))
    for k in extra:stacks[n][k].append(res[k])
  else:
   tag=(eligible,item['source_label'])
   if int(base['A_filtered']) and nchecks[tag]<(2 if eligible else 1):
    res=full(mod,im,x,y,z,m,128)
    for k in fusion_names:
     assert flag(res[k])==gate[k],(uid,k)
     validation.append(dict(id=uid,eligible=int(eligible),model=k,flag=gate[k],largest=component(res[k])))
    nchecks[tag]+=1
   raw=direct(im,m,y,128)
   for k in names:
    if k in ctrl:f=int(anchors_by_id[uid,k]['flag'])
    elif k in raw:f=flag(raw[k])
    else:f=gate[k]
    rows.append(dict(id=uid,label=item['source_label'],model=k,flag=f,A_filtered=base['A_filtered'],combined=base['combined'],legacy_A=anchors_by_id[uid,ctrl[0]]['legacy'],legacy_combined=anchors_by_id[uid,ctrl[1]]['legacy'],eligible=int(eligible)))
   for k in ('separate','detail','learned','fusion'):assert gate[k]==int(base['A_filtered']),(k,uid)
  if (j+1)%64==0 or j+1==len(rr):
   print(group,j+1,len(rr),round(time.monotonic()-tic,2),flush=True)
   writejson(cache/(group+'_progress.json'),dict(group=group,completed=j+1,total=len(rr),elapsed=time.monotonic()-tic))
 if not reuse:
  stored.flush();del m,stored;new_path.with_suffix('.part').replace(new_path)
  writejson(new_path.with_suffix('.json'),dict(ids=ids,hash=source,map_sha=sha(new_path),code=sha(root/'Training/multiscale.py')))
 savecsv(here/(group+'_parity.csv'),validation)
 if group=='benchmark':
  for n in (128,512):
   for k in extra:np.savez_compressed(here/f'Masks/{k}_{n}.npz',ids=ids,pred=stacks[n][k])
  e.names=names;e.here=here;e.metrics()
  for k in ctrl:
   def base(path):return [{a:r[a] for a in ('grid','tp','fp','fn','matched','small','tiny','one','unmatched','splits','merges','edge_f1','pooled_iou')} for r in read(path/'metrics.csv') if r['model']==k]
   assert base(here)==base(prior/'Independent/Results')
 else: savecsv(here/'photos.csv',rows)
 assert record()==start
 writejson(here/(group+'_done.json'),dict(seconds=time.monotonic()-tic,inputs=sha(here/'inputs.csv'),locks=start,weights=source,flags_checked=len(validation),photos_checked=len(validation)//6,reuse=reuse))
@torch.inference_mode()
def external():
 approval=jsonfile(here/'decision.json')
 assert sha(root/'selected.json')==approval['sha']
 assert jsonfile(here/'screen_done.json')['locks']==record()
 manifest=out/'12_Augmentation/Healthy/validation.csv'
 assert sha(manifest)=='48c35a768093329e90122329543c0f3a7076d34bab6cf2f973fb96c1335f56e3'
 processor=prepare();mod,net=runner();rr=read(manifest)
 rows=[]
 assert len(rr)==23
 for j in range(0,len(rr),4):
  block=rr[j:j+4]
  ims=[read_rgb(out/r['photo']) for r in block]
  for item,im,x,y,z in zip(block,ims,*processor(ims),strict=True):
   m=new_map(im,x,y,net)
   controls=assess(im,x,y,z,128)
   controls.update(direct(im,m,y,128))
   rg={k:flag(v) for k,v in controls.items()}
   rg.update(flags(mod,im,x,y,z,m))
   for k,v in rg.items():rows.append(dict(id=item['id'],model=k,flag=v,eligible=int(min(im.size)>=1024)))
 savecsv(here/'external_photos.csv',rows)
 savecsv(here/'external.csv',[dict(model=k,n=23,flags=sum(q['flag'] for q in rows if q['model']==k)) for k in names])
 assert sha(root/'selected.json')==approval['sha']
if __name__=='__main__':
 for task in sys.argv[1:]:
  if task=='external':external()
  elif task in ('benchmark','screen'):job(task)
  else:raise ValueError(task)
