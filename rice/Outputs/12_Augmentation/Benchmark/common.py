from decision import *
import time,os,csv,json,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parent;out=root.parent;old=out/'11_Suppression'/'Benchmark'
sys.path.insert(0,str(old))
import recheck as r11
from recheck import read,sha,ds,Image,Counter,savecsv,label
from eval_fixed import readmodel,torch,inp,forward,res
from predict_maps import examples
from infer import read_image
torch.set_num_threads(int(os.environ.get('BENCH_THREADS','4')))
storage=root/'Maps'
sys.path.insert(0,str(here))
arms=['A','B','C','D','E','legacy']
reference='bright_union_debris'
def jsonfile(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def writejson(p,data):p.write_text(json.dumps(data,indent=2),encoding='utf8')
def lock(tag):
 path=root/'Training'/tag
 if tag=='A' and not (path/'locked.json').exists():path=out/'09_Reviewed'/'Training'/'res512'
 weight=path/'model.safetensors'
 meta=jsonfile(path/'locked.json')
 assert meta['threshold']==.90 and sha(weight)==meta['hash']
 if tag=='A':assert sha(out/'09_Reviewed'/'Training'/'res512'/'model.safetensors')==meta['hash']
 return weight,meta['hash']
def new_maps(tag,group):
 if tag=='A':return r11.maps(group)[1]
 path=storage/f'{tag}_{group}.npy'
 weight,h=lock(tag)
 info=jsonfile(path.with_suffix('.json'))
 assert info['ids']==r11.maps(group)[0] and info['hash']==h and info['map_sha']==sha(path)
 a=np.load(path,mmap_mode='r')
 assert a.dtype==np.float32 and np.isfinite(a).all() and 0<=a.min()<=a.max()<=1
 return a
@torch.inference_mode()
def generate(tag):
 weight,h=lock(tag)
 if tag=='A':return
 print('Generating',tag,h,torch.get_num_threads(),'threads',flush=True)
 e,head=readmodel(weight)
 for group in ('benchmark','screen'):
  path=storage/f'{tag}_{group}.npy'
  if path.exists() and path.with_suffix('.json').exists() and jsonfile(path.with_suffix('.json'))['hash']==h:
   new_maps(tag,group);continue
  rows,source=examples(group);ids=[r['id'] for r in rows]
  assert ids==r11.maps(group)[0]
  n,step=(128,8) if group=='screen' else (512,4)
  part=path.with_suffix('.part')
  x=np.lib.format.open_memmap(part,'w+',dtype='float32',shape=(len(ids),n,n))
  t=time.monotonic();timer=0
  for j in range(0,len(ids),step):
   batch=torch.stack([inp(source(r),512) for r in rows[j:j+step]])
   t0=time.monotonic()
   x[j:j+step]=res(forward(e,head,batch),n)
   timer+=time.monotonic()-t0
   if j%200==0:print(tag,group,j,round(time.monotonic()-t,1),flush=True)
  x.flush();del x;part.replace(path)
  assert h==sha(weight)
  writejson(path.with_suffix('.json'),dict(ids=ids,side=512,threshold=.90,hash=h,map_sha=sha(path),elapsed=time.monotonic()-t,model_seconds=timer,threads=torch.get_num_threads()))
  print('locked maps',tag,group,round(timer,1),flush=True)
if __name__=='__main__':
 for k in sys.argv[1:]:generate(k)

