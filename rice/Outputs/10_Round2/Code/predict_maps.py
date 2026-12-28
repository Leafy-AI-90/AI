from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'09_Reviewed/Code'))
from eval_fixed import *
from approve import save
storage=ROOT/'Maps';storage.mkdir(exist_ok=True)
def get(tag):
 if tag!='update':return model(tag)
 p=ROOT/'Training'
 info=json.loads((p/'locked.json').read_text())
 assert info['hash']==sha(p/'model.safetensors')
 return (*readmodel(p/'model.safetensors'),info['threshold'],512)
def examples(group):
 if group=='screen':
  rows=[r for r in read(old/'photo_screen_details.csv') if r['method']=='encoder']
  assert len(rows)==894
  def source(r):
   with Image.open(ROOT.parent/'02_Sources/JournalData'/r['path']) as im:
    im.draft('RGB',(480,480));return im.convert('RGB')
 else:
  d=ds()
  rows=[r for r in d.rows if r['role'] in (['dev'] if group=='dev' else ['primary','external','challenge'])]
  assert len(rows)==(30 if group=='dev' else 48)
  def source(r):return d.pair(r)[0]
 return rows,source
@torch.inference_mode()
def generate(tag,group):
 rows,loadim=examples(group)
 e,h,t,side=get(tag);path=storage/(tag+'_'+group+'.npy')
 size=128 if group=='screen' else side
 out=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=(len(rows),size,size))
 ids=[r['id'] for r in rows];step=8 if side==256 or group=='screen' else 4
 for j in range(0,len(rows),step):
  x=torch.stack([inp(loadim(r),side) for r in rows[j:j+step]])
  p=forward(e,h,x)
  out[j:j+step]=res(p,size)
  if j%256==0:print(tag,group,j,flush=True)
 out.flush()
 if group=='benchmark' and tag!='update':
  z=np.load(D/'Benchmark'/(tag+'_128.npz'))
  assert ids==list(z['ids']) and np.array_equal(res(torch.from_numpy(out)[:,None],128)>=t,z['pred'])
 jsonout(path.with_suffix('.json'),dict(ids=ids,threshold=t,side=side))
 print('done',tag,group,flush=True)
if __name__=='__main__':
 torch.set_num_threads(int(sys.argv[1]))
 for arg in sys.argv[2:]:
  tag,group=arg.split(':');generate(tag,group)

