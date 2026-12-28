"""Matched optimization with alternate supplemental healthy bags."""
from prep import *
from safetensors.torch import save_file
import math,random,shutil
torch.set_num_threads(3)
SEED=20001
EPOCHS=16
LIMIT=.25
def source():
 rows=read(here/'legacy.csv')+read(here/'new.csv')
 x=torch.from_numpy(np.concatenate([np.load(here/f'{g}.npy') for g in ('legacy','new')]))
 i=0
 for j,r in enumerate(rows):
  r['k']=j;r['s']=i;i+=int(r['n']);r['end']=i
  r['target']=int(r['kind'] in ('Blast','approved'))
 assert i==len(x) and len({r['sha'] for r in rows})==len(rows)
 return rows,x
def plan(rows,ep,arm):
 rng=random.Random(SEED+ep)
 fixed=[r for r in rows if r['role']=='fit']
 pool=[r for r in fixed if r['kind']=='Healthy']
 new=[r for r in rows if r['role']=='new']
 repl=rng.sample(pool,len(new))
 slots=fixed+(new if arm=='multi' else repl)
 order=list(range(len(slots)));rng.shuffle(order)
 assert len(fixed)==439 and len(set(r['id'] for r in fixed))==439
 for q,i in enumerate(order):
  s=SEED+ep*1000+i
  r=slots[i];u=random.Random(s)
  k=list(range(r['s'],r['end']))
  pts=u.sample(k,2) if len(k)>1 else [k[0],k[0]]
  yield dict(epoch=ep,slot=i,seed=s,id=r['id'],kind=r['kind'],target=r['target'],added=int(i>=len(fixed)),index1=pts[0],index2=pts[1])
def aug(t,seed):
 g=torch.Generator().manual_seed(seed)
 n=len(t)
 def rnd(dim,lo,hi):return torch.rand(n,dim,generator=g)*(hi-lo)+lo
 angle=rnd(1,-math.pi,math.pi)
 size=rnd(1,.82,1.16);co=size*angle.cos();si=size*angle.sin()
 flip=torch.sign(rnd(1,-1,1))
 mat=torch.cat([co*flip,-si,rnd(1,-.055,.055),si*flip,co,rnd(1,-.055,.055)],1).reshape(n,2,3)
 x=prepare(t,mat)
 if rnd(1,0,1).mean()<.5:
  x=F.avg_pool2d(F.pad(x.flatten(0,1),(1,1,1,1),mode='reflect'),3,1).reshape_as(x)
 gain=rnd(1,.83,1.17).view(n,1,1,1,1);rgb=rnd(3,.95,1.05).view(n,1,3,1,1)
 gamma=rnd(1,.85,1.15).view(n,1,1,1,1)
 x=x.clamp(0,1).pow(gamma)*gain*rgb+torch.randn(x.shape,generator=g)*.008
 return x.clamp(0,1)
@torch.inference_mode()
def devloss(model,dev,x):
 model.eval()
 idx=[i for r in dev for i in range(r['s'],r['end'])]
 y=np.concatenate([scores(model,z) for z in x[idx].split(64)])
 rloss={};j=0
 for r in dev:
  k=int(r['n']);s=y[j:j+k];j+=k
  err=-np.log(np.clip(s,1e-5,1)).mean() if r['target'] else -np.log(max(1e-5,1-float(s.max())))
  rloss.setdefault(r['kind'],[]).append(float(err))
 v={k:float(np.mean(v)) for k,v in rloss.items()}
 return dict(loss=.5*v['Blast']+.15*v['Brownspot']+.35*v['Healthy'],**v)
def train(arm,rows,x):
 path=here/arm;(path/'epochs').mkdir(parents=True,exist_ok=True)
 torch.manual_seed(SEED)
 model=Net()
 initial={k:v.detach().clone() for k,v in model.named_parameters()}
 dev=[r for r in rows if r['role']=='dev'];assert len(dev)==68
 opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
 schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00015)
 t=time.time();ex=[];hist=[];steps=0
 for ep in range(1,EPOCHS+1):
  model.train();ls=[]
  data=list(plan(rows,ep,arm))
  for step in range(0,len(data),32):
   chunk=data[step:step+32];seed=SEED+ep*10000+step
   idx=[r[f'index{k}'] for r in chunk for k in (1,2)]
   v=aug(x[idx],seed)
   y=torch.tensor([r['target'] for r in chunk]).bool()
   logits=model(v).view(-1,2)
   loss=torch.where(y,F.softplus(-logits).mean(1)*1.7,F.softplus(logits.max(1).values)).mean()
   opt.zero_grad(set_to_none=True);loss.backward()
   nn.utils.clip_grad_norm_(model.parameters(),3,error_if_nonfinite=True);opt.step();steps+=1
   ls.append(float(loss.detach()))
   ex.extend(dict(**r,step=steps,transform_seed=seed,offset=i) for i,r in enumerate(chunk))
  schedule.step()
  devres=devloss(model,dev,x)
  snap=path/'epochs'/f'{ep:02d}.safetensors'
  save_file(model.state_dict(),str(snap))
  hist.append(dict(epoch=ep,train=float(np.mean(ls)),**devres,sha256=sha(snap),seconds=round(time.time()-t,2)))
  save(path/'history.csv',hist)
  if ep in (1,4,8,12,16):print(arm,hist[-1],flush=True)
 save(path/'exposure.csv',ex)
 best=min(hist,key=lambda r:r['loss']);k=best['epoch']
 shutil.copyfile(path/'epochs'/f'{k:02d}.safetensors',path/'model.safetensors')
 model.load_state_dict(load_file(str(path/'model.safetensors')))
 change={k:float((v.detach()-initial[k]).abs().max()) for k,v in model.named_parameters()}
 assert min(change.values())>0 and abs(devloss(model,dev,x)['loss']-best['loss'])<1e-6
 return dict(**best,steps=steps,exposures=len(ex),distinct=len(set(r['id'] for r in ex)),parameters=sum(v.numel() for v in model.parameters()),changes=change,total=hist[-1]['seconds'])
def run():
 assert not (here/'locked.json').exists()
 rows,x=source()
 spec=dict(seed=SEED,limit=LIMIT,epochs=EPOCHS,code=sha(here/'verifier.py'),fit_code=sha(here/'fit20.py'),data=sha(here.parent/'Data/manifest.csv'))
 for arm in ('control','multi'):spec[arm]=train(arm,rows,x)
 tmp=here/'pending.json';tmp.write_text(json.dumps(spec,indent=2))
 tmp.replace(here/'locked.json')
if __name__=='__main__':run()
