"""Compare original A raw with fixed 2x tiled A raw on existing pairs."""
from score import *
from common15 import ds,Image
from scipy.ndimage import label,maximum
dest=here/'Zoom'
def main():
 t=time.monotonic();ids,a,c,b=reference('benchmark')
 zoom=transform('benchmark','zoom')
 dest.mkdir(exist_ok=True);(dest/'Masks').mkdir(exist_ok=True)
 e.here=dest;e.names=['A_raw','zoom_raw','A_filtered','combined'];e.baseline='A_raw'
 arrays={}
 for n in (128,512):
  for name in e.names:
   if name=='zoom_raw':
    masks=np.stack([policy.project(u,n)>=.90 for u in zoom])
   else:
    path=old/('Independent/Results' if name=='combined' else 'Benchmark')/'Masks'/f'{name}_{n}.npz'
    with np.load(path) as z:
     assert list(z['ids'])==ids
     masks=z['pred']
   arrays[name,n]=masks
   np.savez_compressed(dest/'Masks'/f'{name}_{n}.npz',ids=ids,pred=masks)
 e.metrics()
 data=ds();rows=[q for q in data.rows if q['role'] in ('primary','challenge','external')]
 assert ids==[q['id'] for q in rows]
 details=[];overview=[]
 table={(q['model'],q['id'],int(q['grid']),int(q['region'])):q for q in read(dest/'targets.csv')}
 for n in (128,512):
  for j,item in enumerate(rows):
   if item['label']!='Blast':continue
   uid=ids[j]
   im,truth=data.pair(item);y=np.asarray(truth.resize((n,n),Image.Resampling.NEAREST))>127
   ref,k=label(y,np.ones((3,3)))
   peaks=[maximum(policy.project(m[j],n),ref,index=np.arange(1,k+1)) for m in [a,zoom]]
   for idx in range(1,k+1):
    first=table['A_raw',uid,n,idx]
    detail=dict(id=uid,grid=n,region=idx,small=int(first['small']),tiny=int(first['tiny']),area=int(first['area']),peak_A=float(peaks[0][idx-1]),peak_zoom=float(peaks[1][idx-1]))
    for name in e.names:
     q=table[name,uid,n,idx]
     detail[name]=int(q['matched']);detail[name+'_touch']=int(int(q['covered'])>0)
     if name in ('A_raw','zoom_raw'):assert bool(detail[name+'_touch'])==(detail['peak_A' if name=='A_raw' else 'peak_zoom']>=np.float32(.90))
    detail['delta']=detail['zoom_raw']-detail['A_raw']
    detail['touch_delta']=detail['zoom_raw_touch']-detail['A_raw_touch']
    details.append(detail)
  for size in ('all','tiny','small','larger'):
   subset=[q for q in details if q['grid']==n and (size=='all' or size=='larger' and not q['small'] or q.get(size))]
   q=dict(grid=n,size=size,n=len(subset))
   for name in e.names:
    for suffix in ('','_touch'):q[name+suffix]=sum(d[name+suffix] for d in subset)
   for key in ('delta','touch_delta'):
    q[key+'_gained']=sum(d[key]>0 for d in subset);q[key+'_lost']=sum(d[key]<0 for d in subset)
   overview.append(q)
   print(n,size,q['A_raw'],q['zoom_raw'],q['delta_gained'],q['delta_lost'],q['A_raw_touch'],q['zoom_raw_touch'],flush=True)
 savecsv(dest/'paired.csv',details);savecsv(dest/'summary.csv',overview)
 for method in ['A_raw','A_filtered','combined']:
  x=read(old/('Independent/Results' if method=='combined' else 'Benchmark')/'metrics.csv')
  for q in read(dest/'metrics.csv'):
   if q['model']!=method:continue
   v=next(w for w in x if w['model']==method and w['grid']==q['grid'])
   assert all(q[k]==v[k] for k in ('matched','small','tiny','tp','fp','fn','edge_f1','unmatched'))
 writejson(dest/'checks.json',dict(seconds=time.monotonic()-t,verified_pairs=len(details),script=sha(Path(__file__))))
if __name__=='__main__':main()
