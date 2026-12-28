from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'12_Augmentation'/'Benchmark'))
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
torch.set_num_threads(int(os.environ.get('BENCH_THREADS','3')))
storage=root/'Maps'
previous=out/'12_Augmentation'; prior=previous/'Benchmark'
sys.path[:0]=[str(here),str(root/'Training'),str(root/'Audit')]
arms=['A','HN','control','verifier']
training_paths={'A':previous/'Training/A','HN':root/'Training','control':root/'Training/control','verifier':previous/'Training/A'}
for t in ['HN','control']:training_paths[t+'8']=training_paths[t]
reference='bright_union_debris'
def jsonfile(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def writejson(p,data):p.write_text(json.dumps(data,indent=2),encoding='utf8')
def lock(tag):
 path=training_paths[tag]
 if tag in ('HN8','control8'):
  weight=path/'epochs/epoch_08.safetensors'
  row=next(r for r in read(path/'logs/history.csv') if int(r['epoch'])==8)
  assert float(row['threshold'])==.90 and sha(weight)==row['hash']
  return weight,row['hash']
 weight=path/'model.safetensors'
 meta=jsonfile(path/'locked.json')
 assert meta['threshold']==.90 and sha(weight)==meta['hash']
 if tag=='A':assert sha(out/'09_Reviewed'/'Training'/'res512'/'model.safetensors')==meta['hash']
 return weight,meta['hash']
def new_maps(tag,group):
 if tag in ('A','verifier'):return r11.maps(group)[1]
 path=storage/f'{tag}_{group}.npy'
 weight,h=lock(tag)
 info=jsonfile(path.with_suffix('.json'))
 assert info['ids']==r11.maps(group)[0] and info['hash']==h and info['map_sha']==sha(path)
 a=np.load(path,mmap_mode='r')
 assert a.dtype==np.float32 and np.isfinite(a).all() and 0<=a.min()<=a.max()<=1
 return a

