"""Read-only inference map analysis. Original scoring functions write only to this folder."""
from pathlib import Path
import sys,time,json,os
here=Path(__file__).resolve().parent
old=here.parents[2]/'15_Boundaries'
sys.path[:0]=[str(old/'Independent'),str(old/'Benchmark')]
import compare as prior
sys.path[:0]=[str(old/'Independent/Healthy'),str(old/'Independent/Spatial')]
from compare import sha,read,savecsv,writejson,filtered,baseline,np,e,r
from common15 import policy,maps as reference,jsonfile,lock
names=[baseline,'flip','rot90','mean','combined','combined_mean']
def transform(group,t):
 p=here.parent/'Maps'/f'{t}_{group}.npy'
 a=jsonfile(p.with_suffix('.json'));b=jsonfile(old/f'Maps/A_{group}.json')
 assert a['ids']==b['ids'] and a['hash']==lock('A')[1] and a['map_sha']==sha(p)
 if 'original_sha' in a:assert a['original_sha']==b['map_sha']
 m=np.load(p,mmap_mode='r')
 assert m.dtype==np.float32 and m.shape==(len(b['ids']),512,512)
 return m
def maps(group):
 ids,a,c,b=reference(group)
 flip,rot,mean=[transform(group,t) for t in ('flip','rot90','mean')]
 for j in range(0,len(ids),16):
  sl=slice(j,j+16)
  assert np.array_equal(mean[sl],(a[sl]+flip[sl]+rot[sl])/np.float32(3))
 return ids,list(zip(a,flip,rot,mean)),c,b
def predict(im,views,c,b,n):
 a,f,t,m=views
 original=prior.predict(im,a,c,b,n)
 avg=prior.predict(im,m,c,b,n)
 return {baseline:original[baseline],'flip':filtered(f,c,im,n)[0],'rot90':filtered(t,c,im,n)[0],'mean':avg[baseline],'combined':original['combined'],'combined_mean':avg['combined']}
def checkold():
 for k,h in jsonfile(old/'Independent/lock.json').items():assert sha(old/'Independent'/k)==h
 for n in (128,512):
  for tag in [baseline,'combined']:
   p=f'Masks/{tag}_{n}.npz'
   with np.load(old/'Independent/Results'/p) as a,np.load(here/p) as b:
    assert np.array_equal(a['ids'],b['ids']) and np.array_equal(a['pred'],b['pred'])
def overlap(tag,rows,track):
 setof=lambda k:{track(q) for q in rows if q['model']==k}
 keys=setof(baseline)
 assert all(keys==setof(k) for k in names)
 hit=lambda k:{track(q) for q in rows if q['model']==k and q.get('flag',q.get('matched'))=='1'}
 x,y,z,mean,com,mcom=map(hit,names)
 anyview=x|y|z;agree=x&y&z
 return dict(cohort=tag,n=len(keys),original=len(x),flip=len(y),rot90=len(z),all_three=len(agree),some_only=len(anyview-agree),no_view=len(keys-anyview),any_view=len(anyview),flip_lost=len(x-y),flip_added=len(y-x),rot90_lost=len(x-z),rot90_added=len(z-x),mean=len(mean),mean_lost=len(x-mean),mean_added=len(mean-x),new_from_never=len(mean-anyview),combined=len(com),combined_mean=len(mcom),combined_lost=len(com-mcom),combined_added=len(mcom-com))
def patterns(screen=False):
 target=read(here/'targets.csv')
 summaries=[];details=[]
 for n in ('128','512'):
  rows=[q for q in target if q['grid']==n]
  for size in ('tiny','small','larger','all'):
   block=[q for q in rows if size=='all' or size=='larger' and q['small']=='0' or q.get(size)=='1']
   summaries.append(overlap(n+'_'+size,block,lambda q:(q['id'],q['region'])))
  table={(q['id'],q['region'],q['model']):q for q in rows}
  for q in rows:
   if q['model']!=baseline:continue
   detail={k:q[k] for k in ('grid','id','region','area','small','tiny')}
   for k in names:detail[k]=int(table[q['id'],q['region'],k]['matched'])
   detail['delta_mean']=detail['mean']-detail[baseline]
   detail['delta_combined']=detail['combined_mean']-detail['combined']
   details.append(detail)
 savecsv(here/'target_views.csv',details)
 if screen:
  photos=read(here/'photos.csv')
  previous={(q['model'],q['id']):q for q in read(old/'Independent/Results/photos.csv')}
  for q in photos:
   if q['model'] in ('combined',baseline):
    assert all(q[x]==previous[q['model'],q['id']][x] for x in ('flag','pixels','largest'))
  flags=[]
  for label in ('Healthy','Blast'):
   block=[q for q in photos if q['label']==label]
   summaries.append(overlap(label,block,lambda q:q['id']))
   byid={(q['id'],q['model']):q for q in block}
   for q in block:
    if q['model']!=baseline:continue
    f={k:int(byid[q['id'],k]['flag']) for k in names}
    flags.append(dict(id=q['id'],label=label,**f,delta_mean=f['mean']-f[baseline],delta_combined=f['combined_mean']-f['combined']))
  savecsv(here/'photo_views.csv',flags)
 savecsv(here/'stability.csv',summaries)
def main(task):
 t=time.monotonic()
 for mod in [e,r]:
  mod.names=names;mod.here=here;mod.predict=predict;mod.maps=maps
 prior.names=names;prior.results=here
 if task=='masks':
  (here/'Masks').mkdir(exist_ok=True)
  e.masks();e.metrics()
  checkold();patterns(False)
 elif task=='screen':
  e.screening()
  checkold();prior.verify();patterns(True)
  savecsv(here/'current.csv',[r.total(k) for k in names])
 else:raise ValueError(task)
 writejson(here/(task+'_check.json'),dict(seconds=time.monotonic()-t,protocol=sha(here/'protocol.md'),script=sha(Path(__file__)),selection=sha(old/'selected.json')))
if __name__=='__main__':
 for task in sys.argv[1:]:main(task)
