"""Audit local training logs and replay each of the 5,268 randomized views."""
from train_head import *
from collections import Counter
def run():
 check=here/'checks';check.mkdir(exist_ok=True)
 data=read(logs/'exposures.csv');hist=read(logs/'history.csv')
 lock=json.loads((here/'locked.json').read_text())
 assert len(data)==len(fit)*epochs==len({r['hash'] for r in data})==len({r['seed'] for r in data})
 assert len(hist)==len({r['hash'] for r in hist})==epochs
 for i,r in enumerate(hist,1):
  assert int(r['epoch'])==i and sha((here/'epochs'/f'epoch_{i:02d}.safetensors').read_bytes())==r['hash']
 assert lock['hash']==max(hist,key=lambda r:float(r['score']))['hash']==sha((here/'model.safetensors').read_bytes())
 assert {r['id'] for r in data}=={rows[j]['id'] for j in fit}
 assert not {rows[j]['sha'] for j in fit}&{rows[j]['sha'] for j in dev}
 assert not any(r['kind']!='Healthy' and int(r['positive'])==0 for r in data)
 assert not any(r['kind']=='Healthy' and int(r['positive']) for r in data)
 epoch=lock['epoch']
 def stats(v):
  return dict(views=len(v),unique=len({r['hash'] for r in v}),steps=len({r['step'] for r in v}),kinds=dict(Counter(r['kind'] for r in v)),
   view_types=dict(Counter(r['view'] for r in v)),healthy_types=dict(Counter(r['view'] for r in v if r['kind']=='Healthy')),
   tiny_originals=len({r['id'] for r in v if r['view']=='tiny'}),edge_originals=len({r['id'] for r in v if r['view']=='edge'}),
   angles=len({r['angle'] for r in v}),flipped=sum(float(r['flip'])<0 for r in v),blurred=sum(int(r['blur']) for r in v))
 result=dict(all=stats(data),selected=stats([r for r in data if int(r['epoch'])<=epoch]),
    prior_A_fit=dict(Counter(r['role'] for r in rows if r['seen_in_A_fit']=='1')),
    development_counts=dict(Counter(r['kind'] for r in rows if r['role']=='dev')))
 torch.manual_seed(seed)
 org=Multiscale();m=load()
 changed={k:float((p.detach()-dict(org.named_parameters())[k].detach()).abs().max()) for k,p in m.named_parameters()}
 assert min(changed.values())>0 and changed==lock['stage_changes']
 result['changed_tensors']=len(changed)
 print(json.dumps(result),flush=True)
 lookup={(r['id'],int(r['epoch'])):r for r in data}
 for ep in range(1,epochs+1):
  order=[(rows[j]['id'],(ep-1)*30+k+1) for k,b in enumerate(schedule(ep)) for j in b]
  assert order==[(r['id'],int(r['step'])) for r in data if int(r['epoch'])==ep]
 count=0
 for j in fit:
  d=fetch(j);obj=catalog(j,d)
  for ep in range(1,epochs+1):
   x,y,entry=make(j,d,ep,obj)
   r=lookup[(rows[j]['id'],ep)]
   assert all(str(v)==r[k] for k,v in entry.items()),(j,ep)
   count+=1
 result['replayed']=count
 val=setup()
 pred=validate(m,val)
 assert np.array_equal(np.stack([pred[j] for j in dev]),np.load(cache/'dev_predictions.npy'))
 baseline,ref=metrics({j:d['teacher'] for j,d in val.items()},val)
 dev_metrics,_=metrics(pred,val,ref)
 assert baseline==json.loads((logs/'teacher.json').read_text()) and all(lock[k]==v for k,v in dev_metrics.items())
 result['dev_maps_identical']=len(pred)
 (check/'audit.json').write_text(json.dumps(result,indent=2))
 print('Validated',count,'views and',len(pred),'dev maps')
if __name__=='__main__':run()
