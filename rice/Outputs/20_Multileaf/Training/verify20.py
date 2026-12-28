"""Recheck both fits, exposures and development-only selectivity."""
from fit20 import *
from predict20 import predict
from collections import Counter
check=here/'Checks';check.mkdir(exist_ok=True)
@torch.inference_mode()
def verify():
 spec=json.loads((here/'locked.json').read_text())
 rows,x=source()
 arms=['control','multi']
 models={arm:load(arm) for arm in arms};shared=[];newused=set()
 assert spec['data']==sha(here.parent/'Data/manifest.csv') and spec['fit_code']==sha(here/'fit20.py')
 for arm,model in models.items():
  hist=read(here/arm/'history.csv')
  assert len(hist)==16 and min(hist,key=lambda r:float(r['loss']))['sha256']==spec[arm]['sha256']
  for r in hist:assert sha(here/arm/'epochs'/f"{int(r['epoch']):02d}.safetensors")==r['sha256']
  torch.manual_seed(SEED);init=Net()
  delta={k:float((v-dict(init.named_parameters())[k]).abs().max()) for k,v in model.named_parameters()}
  assert delta==spec[arm]['changes'] and min(delta.values())>0
  dev=[r for r in rows if r['role']=='dev']
  assert abs(devloss(model,dev,x)['loss']-spec[arm]['loss'])<1e-6
  used=read(here/arm/'exposure.csv')
  assert len(used)==16*454 and len({r['id'] for r in used})==spec[arm]['distinct']
  assert not {r['id'] for r in used}&{r['id'] for r in dev}
  extra=[r for r in used if r['added']=='1']
  if arm=='multi':
   assert all(v==16 for v in Counter(r['id'] for r in extra).values())
   newused={int(r[k]) for r in extra for k in ('index1','index2')}
   assert len(newused)==45
  shared.append([r for r in used if r['added']=='0'])
  replay=[r for ep in range(1,17) for r in plan(rows,ep,arm)]
  assert all(all(str(q[k])==r[k] for k in q) for q,r in zip(replay,used,strict=True))
 assert shared[0]==shared[1]
 from data import ds
 d=ds()
 paired={r['id']:r for r in read(O/'04_Models/encoder/training.csv')+[r for r in d.rows if r['role']=='dev']}
 others={r['id']:r for r in read(O/'10_Round2/approved.csv')+read(O/'15_Boundaries/Training/logs/healthy.csv')}
 m,extra=ref.fixed();result=[]
 e,h=ref.old.model('res256')[:2]
 for j,r in enumerate(rows):
  if r['role']!='dev':continue
  uid=r['id'];raw=d.read(paired[uid]['photo']) if uid in paired else (O/others[uid]['photo']).read_bytes()
  assert hashlib.sha256(raw).hexdigest()==r['sha']
  im=ref.read_rgb(io.BytesIO(raw))
  with np.load(old/'cache'/f'{j:03d}.npz') as z:a=z['teacher'];target=z['target']
  c=ref.old.forward(e,h,ref.old.inp(im,256)[None])[0,0].numpy()
  active=bool(ref.fusion.screen_flags(im,a,c)['joint'] and not extra.reason(im,a,c))
  row=dict(id=uid,kind=r['kind'],prior=int(active),raw_area=int((a>=.90).sum()),target=int(target.sum()))
  for arm,model in models.items():
   flag,guard,p=inspect(im,a,c,model) if active else (False,'inactive',None)
   row.update({arm:int(active and not flag),arm+'_score':p,'guard':guard})
  result.append(row)
 save(check/'dev.csv',result)
 summary=dict(checkpoints=32,shared_bags=len(shared[0]),new_slots=240,distinct_new_centers=len(newused),dev={})
 for kind in ['Blast','Healthy','Brownspot']:
  group=[r for r in result if r['kind']==kind]
  summary['dev'][kind]=dict(n=len(group),prior=sum(r['prior'] for r in group),eligible=sum(r['guard']=='local' for r in group),control=sum(r['control'] for r in group),multi=sum(r['multi'] for r in group))
 examples=[]
 for uid in ['Rifat0001','Z034']:
  path=O/others[uid]['photo'] if uid in others else here.parent/'Data/images/Z034.jpg'
  im=ref.read_rgb(path)
  baseline=ref.live(im,(128,512))
  for arm in arms:
   out=predict(im,arm,(128,512))
   for g,(mask,info) in out.items():
    assert np.array_equal(mask,baseline[g][0] if not info['veto'] else np.zeros((g,g),bool))
    assert baseline[g][1]['alert']==info['priorAlert']
    examples.append(dict(id=uid,**info))
 save(check/'live.csv',examples)
 (check/'audit.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':verify()
