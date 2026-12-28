from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'Benchmark'))
from score21 import *
import control21 as control
here=Path(__file__).resolve().parent
sys.path.insert(0,str(ref.study/'Fusion'))
def persistence():
 check()
 tic=time.monotonic()
 torch.set_num_threads(5)
 mod=code('Persistence','7e554b9f3fce7f8cc83cc578cfeddd8d2e891ead84e4d868a84c9d2d22444475')
 s.runner()
 votes=[]
 for g in ['benchmark','screen']:
  ids,load,_,a,c,b,m=source(g)
  rr=[r for r in read(dest/'controls.csv') if r['group']==g]
  assert ids==[q['id'] for q in rr]
  active=[j for j,r in enumerate(rr) if int(r['flag'])]
  for j,r in enumerate(rr):
   r.update(eligible=0,veto=0,reason='inactive',score='',repeat_fraction='',both_fraction='')
  for off in range(0,len(active),6):
   idx=active[off:off+6]
   batch=mod.assess_batch([load(j) for j in idx],[a[j] for j in idx],[c[j] for j in idx])
   assert len(batch)==len(idx)
   for j,q in zip(idx,batch):
    assert not q['veto'] or q['eligible']
    rr[j].update(eligible=int(q['eligible']),veto=int(q['veto']),**{k:q[k] for k in ('reason','score','repeat_fraction','both_fraction')})
   if off%60==0:print(g,off,round(time.monotonic()-tic,1),flush=True)
  votes.extend(rr)
  print(g,Counter((r['label'],r['veto']) for r in rr),flush=True)
 savecsv(here/'persistence_votes.csv',votes)
 writejson(here/'persistence_lock.json',dict(digest=sha(Path(mod.__file__)),votes=sha(here/'persistence_votes.csv'),seconds=time.monotonic()-tic,protocol=sha(here/'protocol.md')))
if __name__=='__main__':persistence()
