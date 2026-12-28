"""One retrospective add-only zoom rule, no threshold sweep or selection."""
from score import *
from scipy.ndimage import binary_dilation,label
from common15 import ds,Image
conn=np.ones((3,3),bool)
dest=here/'AddOnly'
def run():
 e.here=dest;e.names=['combined','add_only'];e.baseline='combined'
 (dest/'Masks').mkdir(exist_ok=True,parents=True)
 d=ds();rows=[z for z in d.rows if z['role'] in ('primary','challenge','external')]
 ids=[z['id'] for z in rows];truth=[d.pair(z)[1] for z in rows]
 records=[];tally=[]
 for n in [128,512]:
  def arr(k):
   x=np.load(here/f'Zoom/Masks/{k}_{n}.npz');assert list(x['ids'])==ids;return x['pred']
  base=arr('combined');zoom=arr('zoom_raw')
  if n==128:allow=[max(policy.regions(m)[1][1:],default=0)>=8 for m in base]
  updated=base.copy()
  for j,item in enumerate(rows):
   if not allow[j]:continue
   y=np.asarray(truth[j].resize((n,n),Image.Resampling.NEAREST))>127
   ref,_=label(y,conn)
   comp,count=label(zoom[j],conn)
   areas=np.bincount(comp.ravel())
   ok=areas<32*(n//128)**2;ok[comp[binary_dilation(base[j],structure=conn)]]=False;ok[0]=False
   addition=ok[comp];updated[j]|=addition
   assert not (addition&binary_dilation(base[j],structure=conn)).any()
   for k in np.flatnonzero(ok):
    within=ref[comp==k];uniq=np.unique(within[within>0]);r=int((within>0).sum())
    records.append(dict(id=ids[j],grid=n,label=item['label'],cohort=item['role'],zoom_region=k,area=areas[k],overlap=r,outside=areas[k]-r,targets=len(uniq),touch_ids=' '.join(map(str,uniq))))
  if n==128:assert [max(policy.regions(m)[1][1:],default=0)>=8 for m in updated]==allow
  assert np.all(updated|~base)
  for key,x in [('combined',base),('add_only',updated)]:np.savez_compressed(dest/f'Masks/{key}_{n}.npz',ids=ids,pred=x)
  for lab in ('Blast','Brownspot'):
   rr=[z for z in records if z['grid']==n and z['label']==lab]
   h=dict(grid=n,label=lab,eligible=sum(b and r['label']==lab for b,r in zip(allow,rows)),changed_photos=len(set(z['id'] for z in rr)),added=len(rr),isolated_pixels=sum(z['area']==1 for z in rr),no_reference=sum(not z['targets'] for z in rr),mixed=sum(z['targets']>1 for z in rr),inside=sum(z['overlap'] for z in rr),outside=sum(z['outside'] for z in rr))
   tally.append(h);print(h,flush=True)
 e.metrics()
 savecsv(dest/'added_components.csv',records)
 savecsv(dest/'addition_summary.csv',tally)
 table=read(dest/'targets.csv')
 for n in ('128','512'):
  q=[r for r in table if r['grid']==n and r['model']=='add_only']
  print(n,'gains',[(r['id'],r['region'],r['small'],r['tiny']) for r in q if r['change']=='1'],'losses',[(r['id'],r['region']) for r in q if r['change']=='-1'])
  oldscores=next(q for q in read(old/'Independent/Results/metrics.csv') if q['grid']==n and q['model']=='combined')
  prev=next(q for q in read(dest/'metrics.csv') if q['grid']==n and q['model']=='combined')
  assert all(prev[k]==oldscores[k] for k in ('small','matched','tiny','tp','fp','fn','edge_f1','unmatched'))
 writejson(dest/'checks.json',dict(script=sha(Path(__file__)),primary=sha(old/'selected.json'),verified_no_alert_change=True,verified_no_deletion=True))
if __name__=='__main__':run()
