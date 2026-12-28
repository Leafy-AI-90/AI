"""Run only on locked checkpoints. Re-score the original 48 images with the previous evaluator."""
from train import *
from evaluate_more import measures,agg
from qa import montage
from inject import read
out=root/'05_Benchmark'
tags=['previous','head_only','encoder','with_annotations','all95']
def model(tag):
 if tag=='previous':return load('run02')
 p=runs/tag;lock=json.loads((p/'locked.json').read_text())
 assert digest((p/'model.safetensors').read_bytes())==lock['hash']
 return (*readmodel(p/'model.safetensors'),lock['threshold'])
def boot(records,prev,name,key):
 # Same images in each comparison. Approximate, treating photos as independent.
 def f(rows,ix):
  u=np.array([[r[k] for k in ('tp','fp','fn')] for r in rows])
  t,p,n=u[ix].sum(1).T
  return t/np.maximum(1,t+n+(0 if key.endswith('Brownspot') else p))
 ix=np.random.default_rng(831).integers(len(prev),size=(5000,len(prev)))
 a,b=np.quantile(f(records,ix)-f(prev,ix),[.025,.975])
 return dict(method=name,partition=key,ref=prev[0]['method'],lower=float(a),upper=float(b))
@torch.inference_mode()
def main():
 d=ds();rr=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 assert len(rr)==48 and all((runs/tag/'locked.json').exists() for tag in tags[1:])
 X,_,Y=parts(d,rr);y=Y[:,0].numpy()>0
 old=np.load(base/'run02/probabilities.npz')
 assert list(old['ids'])==[r['id'] for r in rr]
 allrows=[];summary=[];groups={};ci=[];verify=[]
 for tag in tags:
  e,h,t=model(tag);q=probs(h,cache(e,X))[:,0].numpy();pred=q>=t
  if tag=='previous':
   err=float(abs(q-old['probability']).max());assert err<1e-6
   assert np.array_equal(pred,old['probability']>=t)
   jsonout(out/'reproduction.json',dict(max_abs_difference=err,photos=48,threshold=t))
  records=[dict(method=tag,id=r['id'],role=r['role'],label=r['label'],source=r['source'],threshold=t,**measures(y[i],pred[i])) for i,r in enumerate(rr)]
  allrows.extend(records)
  np.savez_compressed(out/(tag+'.npz'),ids=old['ids'],probability=q,threshold=t)
  montage(d,rr,root/'07_Previews'/(tag+'.png'),pred,ncol=8,w=144)
  for role in ['primary','challenge','external','PS','RB','all']:
   for cl in ['Blast','Brownspot']:
    subset=[r for r in records if r['label']==cl and role in ('all',r['role'],r['source'])]
    if not subset:continue
    key=role+'_'+cl
    a=agg(key,tag,subset,cl=='Brownspot');a['threshold']=t
    summary.append(a);groups[tag,key]=subset
    if tag!='previous':
     for ref in ['previous']+({'encoder':['head_only'],'with_annotations':['encoder'],'all95':['encoder']}.get(tag,[])):
      ci.append(boot(subset,groups[ref,key],tag,key))
  print(tag,t,flush=True)
 savecsv(out/'scores.csv',summary);savecsv(out/'per_photo.csv',allrows);savecsv(out/'paired_intervals.csv',ci)
if __name__=='__main__':main()
