"""Verify frozen encoder identity, produce all three native maps, clear temporary features."""
from common15 import *
import tempfile,shutil
def features(e,x):
 x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
 hidden=e(pixel_values=x,output_hidden_states=True).hidden_states
 return [F.pixel_unshuffle(F.avg_pool2d(x,2),2),*hidden]
@torch.inference_mode()
def run():
 if all(mapfile(t,g).exists() and mapfile(t,g).with_suffix('.json').exists() for t in ('A','context','B') for g in ('screen','benchmark')):
  for g in ('screen','benchmark'):maps(g)
  return
 assert shutil.disk_usage(storage).free>9e9
 base,ah=lock('A');a,h=readmodel(base);ctx=model('res256')
 ch=sha(out/'09_Reviewed/Training/res256/model.safetensors')
 with tempfile.TemporaryDirectory(prefix='temp_',dir=storage) as tmp:
  tmp=Path(tmp).resolve()
  assert tmp.parent==storage.resolve() and tmp.name.startswith('temp_')
  groups={}
  for group in ('benchmark','screen'):
   tic=time.monotonic();ids,ap,cp=r11.maps(group);rows,load=examples(group)
   assert ids==[r['id'] for r in rows]
   def start(tag):
    n=256 if tag=='context' else 512
    return np.lib.format.open_memmap(mapfile(tag,group).with_suffix('.part'),mode='w+',dtype='float32',shape=(len(ids),n,n))
   def finish(tag,w,elapsed):
    p=mapfile(tag,group);p.with_suffix('.part').replace(p)
    writejson(p.with_suffix('.json'),dict(ids=ids,hash=w,map_sha=sha(p),elapsed=elapsed,threads=torch.get_num_threads()))
   u=start('A');v=start('context');step=8 if group=='screen' else 4;files=[]
   for j in range(0,len(ids),step):
    images=[load(r) for r in rows[j:j+step]]
    x=torch.stack([inp(i,512) for i in images]);y=torch.stack([inp(i,256) for i in images])
    z=features(a,x);p=tmp/f'{group}_{j}.npz'
    np.savez(p,*[t.numpy() for t in z]);files.append((j,p,sha(p)))
    u[j:j+step]=h(z).sigmoid()[:,0].numpy();v[j:j+step]=forward(*ctx[:2],y)[:,0].numpy()
    for batch,ref in ((u[j:j+step],ap),(v[j:j+step],cp)):
     arr=res(torch.from_numpy(batch)[:,None],ref.shape[-1])
     assert np.allclose(arr,ref[j:j+step],rtol=1e-5,atol=1e-5),(group,j,float(np.max(abs(arr-ref[j:j+step]))))
    if j%200==0:print(group,j,round(time.monotonic()-tic,1),flush=True)
   u.flush();v.flush();del u,v,batch
   elapsed=time.monotonic()-tic;finish('A',ah,elapsed);finish('context',ch,elapsed)
   groups[group]=(ids,files)
   print('Teacher and context ready',group,elapsed,flush=True)
  until=time.monotonic()+5000
  while not (training_paths['B']/'locked.json').exists():
   if '--wait' not in sys.argv or time.monotonic()>until:raise FileNotFoundError('B not locked')
   time.sleep(5)
  path,w=lock('B');b,head=readmodel(path)
  assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
  for group,(ids,files) in groups.items():
   tic=time.monotonic();u=start('B')
   for j,p,ph in files:
    assert sha(p)==ph
    with np.load(p) as data:z=[torch.from_numpy(data[k]) for k in data.files]
    pred=head(z).sigmoid()[:,0].numpy();u[j:j+len(pred)]=pred
   u.flush();del u
   finish('B',w,time.monotonic()-tic)
   print('Boundary maps ready',group,flush=True)
if __name__=='__main__':run()

