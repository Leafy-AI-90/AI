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
previous=out/'12_Augmentation'; prior=out/'14_Encoder/Benchmark'
sys.path[:0]=[str(here),str(root/'Refinement'),str(root/'Training')]
arms=['A','B']
training_paths={'A':previous/'Training/A','B':root/'Training'}
reference='bright_union_debris'
def jsonfile(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def writejson(p,data):p.write_text(json.dumps(data,indent=2),encoding='utf8')
def lock(tag):
 path=training_paths[tag]
 weight=path/'model.safetensors'
 meta=jsonfile(path/'locked.json')
 assert meta['threshold']==.90 and sha(weight)==meta['hash']
 if tag=='A':assert sha(out/'09_Reviewed'/'Training'/'res512'/'model.safetensors')==meta['hash']
 return weight,meta['hash']
from eval_fixed import model
from torch.nn import functional as F
def mapfile(tag,group):return storage/f'{tag}_{group}.npy'
def maps(group):
 ids,a,c=r11.maps(group)
 arr=[]
 for tag in ('A','context','B'):
  path=mapfile(tag,group);info=jsonfile(path.with_suffix('.json'))
  assert info['ids']==ids and info['map_sha']==sha(path)
  if tag!='context':assert info['hash']==lock(tag)[1]
  else:assert info['hash']==sha(out/'09_Reviewed/Training/res256/model.safetensors')
  x=np.load(path,mmap_mode='r');n=256 if tag=='context' else 512
  assert x.shape==(len(ids),n,n) and x.dtype==np.float32
  arr.append(x)
 return ids,*arr

