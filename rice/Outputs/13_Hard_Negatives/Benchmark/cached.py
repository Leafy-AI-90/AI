"""Cache A features exactly once. Remove the temporary files automatically on exit."""
from core13 import *
from torch.nn import functional as F
import tempfile,shutil
def features(e,x):
 x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
 f=e(pixel_values=x,output_hidden_states=True).hidden_states
 return [F.pixel_unshuffle(F.avg_pool2d(x,2),2),*f]
def digest_file(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
@torch.inference_mode()
def run(wait=False):
 pending=['HN','control'] if wait else ['HN','control','HN8','control8']
 if not wait:
  for tag in pending.copy():
   weight,h=lock(tag)
   e,head=readmodel(weight)
   a=readmodel(lock('A')[0])[0]
   assert all(torch.equal(x,y) for x,y in zip(a.state_dict().values(),e.state_dict().values(),strict=True))
   if all((storage/f'{tag}_{k}.json').exists() and (storage/f'{tag}_{k}.npy').exists() for k in ('screen','benchmark')):
    for k in ('screen','benchmark'):new_maps(tag,k)
    pending.remove(tag)
 if not pending:return
 start=time.monotonic()
 base,ah=lock('A');a,h=readmodel(base)
 assert shutil.disk_usage(storage).free>6_000_000_000
 with tempfile.TemporaryDirectory(prefix='features_',dir=storage) as temp:
  folder=Path(temp).resolve()
  assert folder.parent==storage.resolve() and folder.name.startswith('features_')
  groups={};details={}
  for group in ('benchmark','screen'):
   ids,prior_map,ctx=r11.maps(group)
   rows,load=examples(group);assert ids==[r['id'] for r in rows]
   size,step=(512,4) if group=='benchmark' else (128,8)
   keys=[];maxdiff=0;elapsed=time.monotonic()
   for j in range(0,len(rows),step):
    batch=torch.stack([inp(load(r),512) for r in rows[j:j+step]])
    feat=features(a,batch)
    p=folder/f'{group}_{j}.npz'
    np.savez(p,*[v.numpy() for v in feat])
    keys.append((j,p,digest_file(p)))
    with np.load(p) as z:
     decoded=[torch.from_numpy(z[k]) for k in z.files]
    assert all(torch.equal(x,y) for x,y in zip(feat,decoded,strict=True))
    pred=res(h(decoded).sigmoid(),size)
    ref=prior_map[j:j+len(pred)]
    maxdiff=max(maxdiff,float(np.abs(pred-ref).max()))
    assert np.array_equal(pred>=.90,ref>=.90),(group,j,maxdiff)
    if j%200==0:print('A',group,j,'elapsed',round(time.monotonic()-elapsed,1),'max delta',maxdiff,flush=True)
   groups[group]=(ids,size,keys)
   details[group]=dict(n=len(ids),seconds=time.monotonic()-elapsed,input_sha=ah,max_probability_delta=maxdiff,raw_binary_differences=0,temporary_bytes=sum(q.stat().st_size for j,q,k in keys),threads=torch.get_num_threads())
   writejson(here/'feature_verification.json',details)
  print('Frozen features ready',details,flush=True)
  while pending:
   available=[t for t in pending if (training_paths[t]/'locked.json').is_file()]
   if not available:
    if not wait or time.monotonic()-start>7200:raise RuntimeError('No matching training checkpoint')
    time.sleep(5);continue
   tag=available[0];weight,w=lock(tag)
   e,head=readmodel(weight)
   assert e.state_dict().keys()==a.state_dict().keys()
   assert all(torch.equal(v,e.state_dict()[k]) for k,v in a.state_dict().items())
   print('Encoder identical',tag,flush=True)
   for group,(ids,size,keys) in groups.items():
    outpath=storage/f'{tag}_{group}.npy';part=outpath.with_suffix('.part')
    x=np.lib.format.open_memmap(part,'w+',dtype='float32',shape=(len(ids),size,size))
    elapsed=time.monotonic();tm=0
    for j,p,ph in keys:
     assert ph==digest_file(p)
     with np.load(p) as z:batch=[torch.from_numpy(z[k]) for k in z.files]
     t=time.monotonic();pred=res(head(batch).sigmoid(),size);tm+=time.monotonic()-t
     x[j:j+len(pred)]=pred
     if j%400==0:print(tag,group,j,round(time.monotonic()-elapsed,1),flush=True)
    x.flush();del x;part.replace(outpath)
    assert sha(weight)==w
    meta=outpath.with_suffix('.json');tmp=meta.with_suffix('.tmp')
    writejson(tmp,dict(ids=ids,side=512,threshold=.90,hash=w,map_sha=sha(outpath),elapsed=time.monotonic()-elapsed,model_seconds=tm,threads=torch.get_num_threads(),encoder_identical=True))
    tmp.replace(meta)
    print('Locked',tag,group,round(time.monotonic()-elapsed,1),flush=True)
   pending.remove(tag)
if __name__=='__main__':run('--wait' in sys.argv)

