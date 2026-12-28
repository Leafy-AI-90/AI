from pathlib import Path
import time,sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/'10_Round2'/'Code'))
from predict_maps import examples,get,res,forward,inp,jsonout,torch,np,json
cache=here/'Flip';cache.mkdir(exist_ok=True)
@torch.inference_mode()
def run():
 torch.set_num_threads(6)
 e,h,t,side=get('res512')
 for group in ['dev','benchmark','screen']:
  p=cache/('flip_'+group+'.npy')
  rr,loadim=examples(group);ids=[r['id'] for r in rr]
  assert ids==json.loads((here.parents[1]/'10_Round2/Maps'/('res512_'+group+'.json')).read_text())['ids']
  temp=p.with_suffix('.part')
  arr=np.lib.format.open_memmap(temp,mode='w+',dtype='float32',shape=(len(rr),128,128))
  start=time.perf_counter();tm=0
  for j in range(0,len(rr),8):
   a=torch.stack([inp(loadim(r),side) for r in rr[j:j+8]])
   begin=time.perf_counter()
   arr[j:j+8]=res(forward(e,h,a.flip(3)).flip(3),128)
   tm+=time.perf_counter()-begin
   if j%200==0:print(group,j,round(time.perf_counter()-start,2),flush=True)
  arr.flush();assert np.isfinite(arr).all();del arr
  temp.replace(p)
  total=time.perf_counter()-start
  jsonout(p.with_suffix('.json'),dict(ids=ids,side=512,output=128,threads=6,elapsed=total,model_seconds=tm,model_ms_per_image=tm/len(rr)*1e3))
  print(group,len(ids),tm,total,flush=True)
if __name__=='__main__':run()
