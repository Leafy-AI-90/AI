"""Native paired controls before applying the trained verifier."""
from pathlib import Path
import sys,os,importlib.util
dest=Path(__file__).resolve().parent
round20=dest.parent
study=round20.parent/'17_Multiscale'
sys.path.insert(0,str(study/'Benchmark'))
os.environ['BENCH_THREADS']='2'
import score17 as s
from score17 import read,savecsv,sha,jsonfile,writejson,torch,np,Counter,time
blind=study/'Blind/Benchmark'
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
 sys.modules[name]=m;spec.loader.exec_module(m);return m
extra=module('additional_veto20',study/'Blind/veto.py')
names=['A_filtered','combined','joint_veto']
allnames=names+['control','multi']
masks=dest/'Masks'; masks.mkdir(exist_ok=True)
def probabilities(group):
 ids,a,c,b=s.openmaps(group)
 path=study/f'Maps/M_{group}.npy'
 meta=jsonfile(path.with_suffix('.json'))
 assert meta['ids']==ids and meta['map_sha']==sha(path) and meta['hash']==s.candidate_lock()
 return ids,a,c,b,np.load(path,mmap_mode='r')
def gate(im,a,c):
 return bool(extra.veto(im,a,c,None,None))
def predict(im,a,c,b,m,mod):
 anchor=s.assess(im,a,c,b,128)
 initial=s.flags(mod,im,a,c,b,m)['joint']
 return {**{k:int(s.flag(v)) for k,v in anchor.items()},'joint_veto':int(initial and not gate(im,a,c))}
@torch.inference_mode()
def replay():
 tick=time.monotonic()
 for f,v in jsonfile(study/'Blind/veto_manifest.json')['sha256'].items():assert sha(study/f)==v
 start=s.record();protocol=sha(dest/'protocol.md')
 mod,_=s.runner()
 history={r['id']:r for r in read(blind/'screen_photos.csv')}
 oldhash={(q['group'],q['id']):q['full_rgb_sha'] for q in read(study/'Benchmark/input_check.csv')}
 results=[]
 for group in ('benchmark','screen'):
  ids,a,c,b,m=probabilities(group);rr,load=s.data(group)
  assert ids==[q['id'] for q in rr]
  if group=='benchmark':
   previous={}
   path=s.old/'Augmentation/Maps/zoom_benchmark.npy'
   meta=jsonfile(path.with_suffix('.json'));assert meta['ids']==ids and meta['map_sha']==sha(path)
   zz=np.load(path,mmap_mode='r')
   for name in names:
    for side in (128,512):
     fn='extra_veto' if name=='joint_veto' else name
     with np.load(blind/f'Masks/{fn}_{side}.npz') as f:
      assert list(f['ids'])==ids
      previous[name,side]=f['pred']
  for j,row in enumerate(rr):
   uid=ids[j];im=load(row);digest=s.digest(im)
   assert digest==oldhash[group,uid],(uid,digest)
   out=predict(im,a[j],c[j],b[j],m[j],mod)
   if group=='screen':
    old=history[uid];cat=row['source_label']
    assert cat==old['label'] and list(out.values())==[int(old[k]) for k in ('A','C','current')],(uid,out,old)
   else:
    cat=row['label'];remove=False
    for n in (128,512):
     cur=s.assess(im,a[j],c[j],b[j],n)
     joint=s.full(mod,im,a[j],c[j],b[j],m[j],n,zz[j] if min(im.size)>=1024 else None)['joint']
     if n==128:remove=bool(s.flag(joint) and gate(im,a[j],c[j]))
     cur['joint_veto']=np.zeros_like(joint) if remove else joint
     for k,x in cur.items():
      assert np.array_equal(previous[k,n][j],x),(uid,k,n)
      if n==128:assert out[k]==s.flag(x)
   results.append(dict(group=group,id=uid,label=cat,rgb_sha=digest,**out))
   if j%150==0:print(group,j,'elapsed',round(time.monotonic()-tick,1),flush=True)
  if group=='benchmark':
   for (k,n),stack in previous.items():np.savez_compressed(masks/f'{k}_{n}.npz',ids=ids,pred=stack)
 assert len(results)==942 and s.record()==start
 savecsv(dest/'controls.csv',results)
 writejson(dest/'replayed.json',dict(seconds=time.monotonic()-tick,protocol=protocol,controls=sha(dest/'controls.csv'),model_locks=start,veto=sha(study/'Blind/veto.py'),old_default=sha(study/'selected.json')))
 print('replayed',len(results),flush=True)
if __name__=='__main__':replay()

