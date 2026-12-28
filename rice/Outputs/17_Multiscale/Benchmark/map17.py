"""Full RGB audit and native probability cache. Cached screen inputs require byte identity."""
from pathlib import Path
import sys,io,os,time,hashlib,json,csv
here=Path(__file__).resolve().parent
root=here.parent;out=root.parent;prior=out/'15_Boundaries';old=out/'16_Diagnosis'
sys.path.insert(0,str(prior/'Benchmark'))
import evaluate15 as e
from common15 import ds,sha,read,jsonfile,writejson,savecsv,inp,model,forward,torch,F,lock,readmodel,filtered,policy,np,Image
from infer import read_image
from native import read_rgb
cache=root/'Maps'
cache.mkdir(exist_ok=True)
threads=int(os.environ.get('BENCH_THREADS','3'))
torch.set_num_threads(threads)
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def data(group):
 if group=='benchmark':
  d=ds();rows=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
  def load(r):return read_rgb(io.BytesIO(d.read(r['photo'])))
 elif group=='screen':
  rows=read(out/'09_Reviewed/Benchmark/res512_screen.csv')
  def load(r):return read_rgb(out/'02_Sources/JournalData'/r['path'])
 else:raise KeyError(group)
 return rows,load
def hsh():return dict(A=lock('A')[1],context=sha(out/'09_Reviewed/Training/res256/model.safetensors'),B=lock('B')[1])
def openmaps(group):
 ids=[r['id'] for r in data(group)[0]]
 arrays=[]
 for tag,h in hsh().items():
  path=cache/f'{tag}_{group}.npy' if group=='screen' else prior/f'Maps/{tag}_benchmark.npy'
  m=jsonfile(path.with_suffix('.json'))
  assert m['ids']==ids and m['hash']==h and sha(path)==m['map_sha']
  v=np.load(path,mmap_mode='r');n=256 if tag=='context' else 512
  assert v.shape==(len(ids),n,n) and v.dtype==np.float32
  arrays.append(v)
 return ids,*arrays
def prepare():
 a,ha=readmodel(lock('A')[0]);b,hb=readmodel(lock('B')[0])
 assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
 ctx=model('res256')
 def run(ims):
  x=torch.stack([inp(im,512) for im in ims])
  y=torch.stack([inp(im,256) for im in ims])
  x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
  feats=[F.pixel_unshuffle(F.avg_pool2d(x,2),2),*a(pixel_values=x,output_hidden_states=True).hidden_states]
  return ha(feats).sigmoid()[:,0].numpy(),forward(*ctx[:2],y)[:,0].numpy(),hb(feats).sigmoid()[:,0].numpy()
 return run
@torch.inference_mode()
def generate():
 start=time.monotonic()
 if (cache/'verified.json').exists():
  for g in ('benchmark','screen'):openmaps(g)
  assert sha(here/'native.py')==jsonfile(cache/'verified.json')['decoder']
  return
 processor=prepare()
 d=ds();records=[]
 for group in ('benchmark','screen'):
  rows,load=data(group)
  ids,*oldmaps=e.maps(group)
  assert ids==[r['id'] for r in rows]
  mapping=hsh()
  def scratch(tag):
   n=256 if tag=='context' else 512
   return np.lib.format.open_memmap(cache/f'{tag}_{group}.part',mode='w+',dtype='float32',shape=(len(rows),n,n))
  outs=[scratch(tag) for tag in mapping] if group=='screen' else None
  jobs=[];ims=[];mx=0;tested=0
  def flush():
   nonlocal mx,tested
   for j,p in enumerate(processor(ims)):
    if group=='benchmark':
     orig=oldmaps[j][jobs];delta=float(np.max(np.abs(p-orig)))
     assert delta<1e-5 and np.array_equal(p>=.9,orig>=.9)
     mx=max(mx,delta)
    else:outs[j][jobs]=p
   tested+=len(jobs);jobs.clear();ims.clear()
  for i,row in enumerate(rows):
   im=load(row)
   if group=='benchmark':
    raw=d.read(row['photo']);path=io.BytesIO(raw);prev=d.pair(row)[0]
   else:
    path=out/'02_Sources/JournalData'/row['path'];prev=read_image(path,'screen')
   native=read_image(path,'native')
   assert im.mode==native.mode=='RGB' and im.size==native.size and im.tobytes()==native.tobytes()
   same=prev.size==im.size and prev.tobytes()==im.tobytes()
   records.append(dict(id=row['id'],group=group,width=im.width,height=im.height,full_rgb_sha=digest(im),live_decode_equal=1,previous_equal=int(same)))
   if group=='benchmark':
    assert same
   if group=='screen' and same:
    for j,z in enumerate(outs):z[i]=oldmaps[j][i]
   else:
    jobs.append(i);ims.append(im)
   if len(jobs)>=(4 if group=='benchmark' else 8):flush()
   if (i+1)%64==0 or i+1==len(rows):
    progress=dict(group=group,count=i+1,total=len(rows),seconds=round(time.monotonic()-start,1),threads=threads)
    writejson(cache/'progress.json',progress);print(progress,flush=True)
  if ims:flush()
  if group=='benchmark':
   assert tested==48;writejson(cache/'benchmark_verified.json',dict(n=tested,max_diff=mx,old_rgb_identical=True))
  else:
   assert tested==700,tested
   for q in outs:q.flush()
   del q,z,outs
   for tag,h in mapping.items():
    path=cache/f'{tag}_{group}.npy'
    path.with_suffix('.part').replace(path)
    writejson(path.with_suffix('.json'),dict(ids=ids,hash=h,map_sha=sha(path),live_decode=True,recomputed=tested))
 savecsv(here/'input_check.csv',records)
 writejson(cache/'verified.json',dict(elapsed=time.monotonic()-start,threads=threads,decoder=sha(here/'native.py'),inputs=sha(here/'input_check.csv'),screen_reused=194,screen_regenerated=700,benchmark_reverified=48))
if __name__=='__main__':generate()
