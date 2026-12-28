"""Terminal checkpoint diagnostic only. No role in pipeline selection."""
from score17 import *
dest=here/'Epoch12'
selected=['M_raw','M_filtered']
def run():
 t=time.monotonic()
 (dest/'Masks').mkdir(exist_ok=True,parents=True)
 log=read(root/'Training/logs/history.csv')
 last=root/'Training/epochs/epoch_12.safetensors'
 assert len(log)==12 and log[-1]['hash']==sha(last)
 assert max(log,key=lambda r:float(r['score']))['hash']==candidate_lock()
 net=multiscale.Multiscale()
 net.load_state_dict(multiscale.load_file(str(last)))
 net=net.eval().to(memory_format=torch.channels_last)
 for group in ('benchmark','screen'):
  ids,a,c,b=openmaps(group);rows,load=data(group)
  if group=='benchmark':stacks={n:{k:[] for k in selected} for n in (128,512)}
  else:records=[]
  for j,q in enumerate(rows):
   im=load(q);m=new_map(im,a[j],c[j],net)
   if j%160==0:print(group,j,time.monotonic()-t,flush=True)
   for n in ([128,512] if group=='benchmark' else [128]):
    pred=direct(im,m,c[j],n)
    for k,p in pred.items():
     if group=='benchmark':stacks[n][k].append(p)
     else:records.append(dict(id=q['id'],label=q['source_label'],model=k,flag=flag(p),largest=component(p)))
  if group=='benchmark':
   for n in (128,512):
    for k in ctrl:
     with np.load(here/f'Masks/{k}_{n}.npz') as z:
      assert list(z['ids'])==ids
      stacks[n][k]=z['pred']
    for k,p in stacks[n].items():np.savez_compressed(dest/f'Masks/{k}_{n}.npz',ids=ids,pred=p)
   e.here=dest;e.names=ctrl+selected;e.metrics()
  else:savecsv(dest/'photos.csv',records)
 writejson(dest/'checks.json',dict(terminal=sha(last),selected=candidate_lock(),elapsed=time.monotonic()-t,role='secondary diagnostic only'))
def compare():
 paired=[];score=[];metrics=[];details=[]
 for k in selected:
  q={f:read(path/'photos.csv') for f,path in [('epoch4',here),('epoch12',dest)]}
  summary=dict(model=k)
  for label in ('Healthy','Blast'):
   sets=[]
   for f,records in q.items():
    block=[r for r in records if r['label']==label and r['model']==k]
    assert len(block)==(420 if label=='Healthy' else 474)
    sets.append({r['id'] for r in block if int(r['flag'])})
    summary[f+'_'+label]=len(sets[-1])
   x,y=sets;summary[label+'_lost']=len(x-y);summary[label+'_gained']=len(y-x)
   for uid in sorted(x^y):paired.append(dict(model=k,label=label,id=uid,epoch4=int(uid in x),epoch12=int(uid in y)))
  score.append(summary)
  for n in ('128','512'):
   hits={}
   for f,path in [('epoch4',here),('epoch12',dest)]:
    m=next(r for r in read(path/'metrics.csv') if r['grid']==n and r['model']==k)
    metrics.append(dict(epoch=f,**m))
    hits[f]={(r['id'],r['region']):r for r in read(path/'targets.csv') if r['grid']==n and r['model']==k}
   for uid,region in hits['epoch4']:
    x,y=[hits[f][uid,region] for f in ('epoch4','epoch12')]
    if x['matched']!=y['matched']:details.append(dict(model=k,grid=n,id=uid,region=region,small=x['small'],tiny=x['tiny'],epoch4=x['matched'],epoch12=y['matched']))
 savecsv(dest/'screen.csv',score);savecsv(dest/'paired_metrics.csv',metrics)
 if paired:savecsv(dest/'photo_changes.csv',paired)
 if details:savecsv(dest/'target_changes_paired.csv',details)
 print(score)
if __name__=='__main__':
 if 'compare' in sys.argv:compare()
 else:run()
