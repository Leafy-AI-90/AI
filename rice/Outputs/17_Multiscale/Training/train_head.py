"""Twelve randomized passes over new-fit originals. No benchmark masks or photo screen."""
from multiscale import *
from prepare import O,cache,logs,read,save,sha
from scipy.ndimage import label,binary_dilation,binary_erosion,maximum_filter
from scipy.optimize import linear_sum_assignment
from safetensors.torch import save_file
from PIL import ImageOps
from zipfile import ZipFile
import io,time,math,random,shutil
torch.set_num_threads(5)
seed=17051
epochs=12
K=192
rows=read(logs/'roster.csv')
fit=[int(r['index']) for r in rows if r['role']=='fit']
dev=[int(r['index']) for r in rows if r['role']=='dev']
assert len(fit)==439 and len(dev)==68
assert not {rows[j]['fold_group'] for j in fit}&{rows[j]['fold_group'] for j in dev}
def fetch(j):
 with np.load(cache/f'{j:03d}.npz') as f:return {k:f[k] for k in f.files}
def catalog(j,d):
 r=rows[j];kind=r['kind'];a=d['teacher']
 if kind!='Healthy':
  ids,n=label(d['target'],np.ones((3,3)))
  sizes=np.bincount(ids.ravel())
  yy,xx=np.nonzero(ids)
  u=ids[yy,xx];centers=[]
  for k in range(1,n+1):
   x=xx[u==k];y=yy[u==k]
   ii=np.argmin((x-x.mean())**2+(y-y.mean())**2)
   centers.append((float((x[ii]+.5)/512),float((y[ii]+.5)/512),int(sizes[k])))
  return centers
 # Strong local contrast near an A response selects actual margin negatives.
 rgb=np.asarray(Image.fromarray(d['rgb']).resize((256,256),Image.Resampling.BILINEAR),np.float32)
 dy,dx=np.gradient(rgb.mean(2));grad=maximum_filter(np.hypot(dy,dx),size=5)
 edge=grad>=18
 p=a.reshape(256,2,256,2).max((1,3))
 def coords(importance):
  top=np.argpartition(importance.ravel(),-96)[-96:]
  return [(float((i%256+.5)/256),float((i//256+.5)/256),0) for i in top if importance.flat[i]>=0]
 return coords(np.where(edge,p,-1)),coords(p)
def setup():
 from data import ds
 dataset=ds()
 orig={r['id']:r for r in read(O/'04_Models/encoder/training.csv')+[r for r in dataset.rows if r['role']=='dev']}
 healthy={r['id']:r for r in read(O/'15_Boundaries/Training/logs/healthy.csv')}
 val={}
 for j in dev:
  r=rows[j];uid=r['id']
  b=(O/healthy[uid]['photo']).read_bytes() if uid in healthy else dataset.read(orig[uid]['photo'])
  assert sha(b)==r['sha']
  with Image.open(io.BytesIO(b)) as src:im=ImageOps.exif_transpose(src).convert('RGB')
  d=fetch(j);d['lo']=np.array(resized(im,512))
  assert np.array_equal(np.asarray(resized(im,1024)),d['rgb'])
  val[j]=d
 return val
def make(j,d,ep,candidates):
 r=rows[j];kind=r['kind'];g=random.Random(seed+ep*10000+j)
 ht,wd=d['mark'].shape
 full=(ep+j)%3==0
 edge=False;size=-1
 if full:
  cx=cy=.5;target='full'
 elif kind=='Healthy':
  edges,peaks=candidates
  edge=bool(edges) and (ep+j)%3==1
  cx,cy,size=g.choice(edges if edge else peaks);target='edge' if edge else 'hard'
 else:
  pool=candidates
  if kind!='Brownspot':
   tiny=[u for u in pool if u[-1]<=64]
   small=[u for u in pool if u[-1]<512]
   if (ep+j)%3==1 and tiny:pool=tiny
   elif small:pool=small
  cx,cy,size=g.choice(pool)
  target='brown' if kind=='Brownspot' else ('tiny' if size<=64 else 'small' if size<512 else 'large')
 theta=math.radians(g.uniform(-180,180))
 co,si=math.cos(theta),math.sin(theta)
 flip=g.choice([-1.,1.])
 # Full view fits the entire rotated rectangle. Crop span converts to effective source scale.
 if full:
  span=max(abs(co)*wd+abs(si)*ht,abs(si)*wd+abs(co)*ht)*g.uniform(1.01,1.09)
 else:
  scale=g.uniform(670,1350) if target in ('tiny','edge') else g.uniform(380,1080)
  span=1024*K/scale
  cx+=g.uniform(-.14,.14)*span/wd;cy+=g.uniform(-.14,.14)*span/ht
 mat=torch.tensor([[flip*co*span/wd,-si*span/wd,cx*2-1],[flip*si*span/ht,co*span/ht,cy*2-1]],dtype=torch.float32)
 grid=F.affine_grid(mat[None],(1,3,K,K),align_corners=False)
 def warp(x,mode='bilinear',pad='zeros'):
  return F.grid_sample(x[None],grid,mode=mode,padding_mode=pad,align_corners=False)[0]
 x=warp(torch.from_numpy(d['rgb']).permute(2,0,1).float(),pad='border')/255
 valid=(grid[0].abs()<=1).all(-1)
 y,clear=warp(torch.from_numpy(np.stack([d['mark'],d['clear']])).float(),'nearest')
 t=warp(torch.from_numpy(d['teacher'])[None])[0]
 if kind!='Healthy' and not y.any():
  # Exact component focus if the random view erases every positive.
  gg=random.Random(seed+ep*10000+j)
  for _ in range(3):gg.random()
  return fallback(j,d,ep,candidates,theta,flip,gg)
 return color(j,ep,g,x,y,clear,t,valid,target,size,cx,cy,span,theta,flip)
def fallback(j,d,ep,candidates,theta,flip,g):
 yy,xx=np.nonzero(d['mark']);i=g.randrange(len(xx))
 p=K//2;h,w=d['mark'].shape
 x0=int(xx[i])-p;y0=int(yy[i])-p
 gy,gx=torch.meshgrid(torch.arange(K)+y0,torch.arange(K)+x0,indexing='ij')
 valid=(gx>=0)&(gx<w)&(gy>=0)&(gy<h)
 sx=gx.clamp(0,w-1);sy=gy.clamp(0,h-1)
 x=torch.tensor(d['rgb'][sy,sx]).permute(2,0,1).float()/255
 y=torch.tensor(d['mark'][sy,sx]).float()*valid;clear=torch.tensor(d['clear'][sy,sx]).float()*valid
 t=F.grid_sample(torch.tensor(d['teacher'])[None,None],torch.stack([(sx+.5)*2/w-1,(sy+.5)*2/h-1],-1)[None],align_corners=False)[0,0]
 return color(j,ep,g,x,y,clear,t,valid,'fallback',-1,float(xx[i]/w),float(yy[i]/h),K,0.,1.)
def color(j,ep,g,x,y,clear,t,valid,target,size,cx,cy,span,theta,flip):
 gain=g.uniform(.82,1.18);gamma=g.uniform(.82,1.18)
 rgb=[g.uniform(.93,1.07) for _ in range(3)]
 contrast=g.uniform(.85,1.15)
 x=(((x.clamp(0,1).pow(gamma)-.4)*contrast+.4)*gain*x.new_tensor(rgb)[:,None,None])
 noise=g.uniform(0,.014);x=x+noise*torch.randn(x.shape,generator=torch.Generator().manual_seed(seed+10000*ep+j))
 blur=g.random()<.15
 if blur:x=F.avg_pool2d(F.pad(x[None],(1,1,1,1),mode='reflect'),3,stride=1)[0]
 x=x.clamp(0,1)
 assert rows[j]['kind']=='Healthy' or y.any()
 assert not (y*clear).any()
 log=dict(id=rows[j]['id'],epoch=ep,seed=seed+10000*ep+j,kind=rows[j]['kind'],view=target,focus_area512=size,
  cx=cx,cy=cy,span=span,angle=math.degrees(theta),flip=flip,gain=gain,gamma=gamma,contrast=contrast,rgb=rgb,
  noise=noise,blur=int(blur),positive=int(y.sum()),clear=int(clear.sum()),valid=int(valid.sum()),hash=sha(x.numpy().tobytes()))
 return x,torch.stack([y,clear,t,valid.float()]),log
def schedule(ep):
 g=random.Random(seed+ep)
 pools=[[i for i in fit if rows[i]['kind']==k] for k in ('Blast','Brownspot','approved','Healthy')]
 for p in pools:g.shuffle(p)
 bins=[[] for _ in range(30)]
 for pool in pools:
  start=g.randrange(30)
  for j,i in enumerate(pool):bins[(j+start)%30].append(i)
 return bins
def mean(x,m):
 return (x*m).sum((1,2))/m.sum((1,2)).clamp_min(1)
def objective(res,targets,kind,weight):
 y,n,t,valid=targets.unbind(1)
 blast,brown,partial,healthy=[torch.tensor([k==name for k in kind]) for name in ['Blast','Brownspot','approved','Healthy']]
 logits=prior(t)+res
 p=logits.sigmoid()
 # Dense calibrated pixel objective, region-normalized positive terms and mild hard negatives.
 a=logits[blast];r=y[blast];m=valid[blast]
 loss=mean(F.binary_cross_entropy_with_logits(a,r,pos_weight=a.new_tensor(3.),reduction='none'),m).mean()
 q=p[blast];dice=1-((2*(q*r*m).sum((1,2))+1)/(((q+r)*m).sum((1,2))+1)).mean()
 pos=mean(F.softplus(math.log(9)-logits),y*valid)
 keep=mean((t-p).relu().square(),(t>=.9)*y*valid)
 support=(weight[partial]*(pos[partial]+1.5*mean(F.softplus(logits[partial]),n[partial]*valid[partial]))).mean()
 penalty=mean(F.softplus(logits[brown]),y[brown]*valid[brown]).mean()
 hard=F.softplus(logits[healthy].masked_fill(~valid[healthy].bool(),-30).flatten(1).topk(96,dim=1).values).mean()
 prior_loss=.65*(keep[blast].mean()+(weight[partial]*keep[partial]).mean())
 total=loss+dice+.06*pos[blast].mean()+.035*support+.10*penalty+.023*hard+prior_loss+.0007*(res.square()*valid).mean()
 return total,[v.detach().item() for v in (total,dice,prior_loss,hard)]
def metrics(pred,val,ref=None):
 from scipy.optimize import linear_sum_assignment
 hits=set();flags=set();tiny=set();small=set();bad=set()
 tp=union=bp=barea=0
 for j,q in pred.items():
  r=rows[j];y=val[j]['target'];p=q>=.9
  if r['kind']=='Brownspot':
   bp+=int((p&y).sum());barea+=int(y.sum());continue
  reduced=(q[1::4,1::4]+q[1::4,2::4]+q[2::4,1::4]+q[2::4,2::4])*.25
  alert=np.bincount(label(reduced>=.9,np.ones((3,3)))[0].ravel())[1:].max(initial=0)>=8
  if r['kind']=='Healthy':
   if alert:bad.add(j)
   continue
  if alert:flags.add(j)
  tp+=int((p&y).sum());union+=int((p|y).sum())
  z,k=label(y,np.ones((3,3)));g,l=label(p,np.ones((3,3)))
  tab=np.bincount((z*(l+1)+g).ravel(),minlength=(k+1)*(l+1)).reshape(k+1,l+1)
  area=tab.sum(1)[1:];overlap=tab[1:,1:]
  iou=overlap/np.maximum(area[:,None]+tab.sum(0)[None,1:]-overlap,1)
  a,b=linear_sum_assignment(iou,maximize=True)
  hits.update((j,q) for q in a[iou[a,b]>=.5])
  tiny.update((j,q) for q in np.where(area<=64)[0]);small.update((j,q) for q in np.where(area<512)[0])
 old,previous=ref or (hits,flags)
 h=len(hits&small);t=len(hits&tiny)
 score=tp/union+.3*h/len(small)+.15*t/len(tiny)-.12*len(bad)/36-.3*bp/barea-.1*len(old-hits)/max(1,len(old))-.2*len(previous-flags)/max(1,len(previous))
 return dict(score=score,iou=tp/union,small=h,small_n=len(small),tiny=t,tiny_n=len(tiny),healthy=len(bad),blast=len(flags),brown=bp/barea,lost_hits=len(old-hits),lost_alerts=len(previous-flags)),(hits,flags)
@torch.inference_mode()
def validate(model,val):
 model.eval();scores={}
 for j,d in val.items():
  p,q=combine(d['teacher'],detail(d['lo'],model),detail(d['rgb'],model))
  scores[j]=(p.numpy()+q.numpy())*.5
 return scores
def run():
 assert not (here/'locked.json').exists()
 tic=time.time();torch.manual_seed(seed)
 val=setup();initial={j:v['teacher'] for j,v in val.items()}
 baseline,ref=metrics(initial,val)
 print('Original A dev',baseline,flush=True)
 model=Multiscale().to(memory_format=torch.channels_last)
 start={k:v.detach().clone() for k,v in model.named_parameters()}
 opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
 sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*30,eta_min=.0002)
 snaps=here/'epochs';snaps.mkdir(exist_ok=True)
 (logs/'teacher.json').write_text(json.dumps(baseline,indent=2))
 cat={};hist=[];exposures=[];record=[]
 for ep in range(1,epochs+1):
  model.train()
  for k,indices in enumerate(schedule(ep)):
   batch=[]
   for j in indices:
    d=fetch(j)
    if j not in cat:cat[j]=catalog(j,d)
    batch.append(make(j,d,ep,cat[j]))
   images=torch.stack([v[0] for v in batch]).contiguous(memory_format=torch.channels_last)
   targets=torch.stack([v[1] for v in batch])
   opt.zero_grad(set_to_none=True)
   residual=model(images)
   loss,parts=objective(residual,targets,[rows[j]['kind'] for j in indices],torch.tensor([float(rows[j]['weight']) for j in indices]))
   loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3,error_if_nonfinite=True)
   opt.step();sched.step();record.append(parts)
   exposures.extend(dict(step=(ep-1)*30+k+1,**v[2]) for v in batch)
   if ep==1 and k in (0,9):print('Step',k+1,round(time.time()-tic,1),flush=True)
  assert len({r['id'] for r in exposures[-len(fit):]})==len(fit)
  snap=snaps/f'epoch_{ep:02d}.safetensors'
  save_file({k:v.contiguous() for k,v in model.state_dict().items()},str(snap))
  metric,_=metrics(validate(model,val),val,ref)
  item=dict(epoch=ep,**metric,**dict(zip(['loss','dice_loss','keep_loss','hard_loss'],np.mean(record,axis=0).tolist())),hash=sha(snap.read_bytes()),seconds=round(time.time()-tic,1))
  hist.append(item);record=[]
  save(logs/'history.csv',hist);save(logs/'exposures.csv',exposures)
  print(ep,metric,item['seconds'],flush=True)
 best=max(hist,key=lambda r:r['score'])
 path=here/'model.safetensors';shutil.copyfile(snaps/f"epoch_{best['epoch']:02d}.safetensors",path)
 m=Multiscale();m.load_state_dict(load_file(str(path)));m.eval().to(memory_format=torch.channels_last)
 changes={k:float((p.detach()-start[k]).abs().max()) for k,p in m.named_parameters()}
 assert min(changes.values())>0 and sha(path.read_bytes())==best['hash']
 scores=validate(m,val)
 check,_=metrics(scores,val,ref);assert abs(check['score']-best['score'])<1e-9
 np.save(cache/'dev_predictions.npy',np.stack([scores[j] for j in dev]))
 lock=dict(**best,threshold=.9,side=512,epochs=epochs,exposures=len(exposures),fit=len(fit),dev=len(dev),trainable=sum(p.numel() for p in m.parameters()),seed=seed,seconds_total=round(time.time()-tic,1),stage_changes=changes)
 tmp=here/'pending.json';tmp.write_text(json.dumps(lock,indent=2));tmp.replace(here/'locked.json')
 print('Locked',best,flush=True)
if __name__=='__main__':run()
