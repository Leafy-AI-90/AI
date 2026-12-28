from data import *
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment
here=Path(__file__).resolve().parent
saved=here.parents[1]/'09_Reviewed'/'Benchmark'
class ev:old=here.parents[1]/'05_Benchmark'
tags=missing=['mobile_generic']
def read(p):return list(csv.DictReader(open(p,encoding='utf-8-sig')))
def gather():
 d=ds();rr=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 refs={j:np.asarray(d.pair(r)[1]) for j,r in enumerate(rr) if r['label']=='Blast'}
 old_screen=read(ev.old/'photo_screen_details.csv')
 screenmap={r['id']:r['source_label'] for r in old_screen if r['method']=='encoder'}
 assert len(screenmap)==894
 summary=[];screen=[];frags=[]
 for tag in tags:
  path=here if tag in missing else saved
  scores=read(path/(tag+'_results.csv'))
  for grid in (128,512):
   v={r['partition']:r for r in scores if int(r['grid'])==grid}
   a=v['all_Blast'];b=v['all_Brownspot']
   summary.append(dict(model=tag,grid=grid,threshold=a['threshold'],small=a['small_match'],total_small=a['small_count'],tiny=a['tiny_hit'],total_tiny=a['tiny'],matched=a['matched'],regions=a['regions'],unmatched=a['unmatched'],pooled_iou=a['IoU'],primary=v['primary_Blast']['IoU'],challenge=v['challenge_Blast']['IoU'],external=v['external_Blast']['IoU'],brown=b['brown_overlap']))
   z=np.load(path/(tag+'_'+str(grid)+'.npz'));assert list(z['ids'])==[r['id'] for r in rr] and float(z['threshold'])==float(a['threshold'])
   cc=[];counts={}
   for j,y in refs.items():
    gt=np.asarray(Image.fromarray(y).resize((grid,grid),Image.Resampling.NEAREST))>127
    p=z['pred'][j]
    aa,n=label(gt,np.ones((3,3)));bb,m=label(p,np.ones((3,3)))
    tab=np.bincount((aa*(m+1)+bb).ravel(),minlength=(n+1)*(m+1)).reshape(n+1,m+1)
    area=tab.sum(0)[1:];i=tab[1:,1:]
    q=i/np.maximum(tab.sum(1)[1:,None]+area[None,:]-i,1)
    u,w=linear_sum_assignment(q,maximize=True)
    misses=np.ones(m,dtype=bool);misses[w[q[u,w]>=.5]]=False
    cc.extend(area[misses]);counts[rr[j]['id']]=int(misses.sum())
   assert len(cc)==int(a['unmatched'])
   frags.append(dict(tag=tag,grid=grid,total=len(cc),one=cc.count(1),four_or_fewer=sum(i<=4 for i in cc),median=float(np.median(cc)),most=max(counts,key=counts.get),peak=max(counts.values())))
  detail=read(path/(tag+'_screen.csv')) if tag in missing else [r for r in old_screen if r['method']==tag]
  assert len(detail)==894 and screenmap=={r['id']:r['source_label'] for r in detail}
  for cl in ['Blast','Healthy']:
   s=[r for r in detail if r['source_label']==cl]
   flag=sum(int(r['flag']) for r in s)
   screen.append(dict(method=tag,label=cl,n=len(s),flagged=flag,frac=flag/len(s)))
 for filename,records in [('comparison',summary),('fragments',frags),('screen_summary',screen)]:
  f=here/('mobile_'+filename+'.csv');savecsv(f,records)
  existing=read(saved/(filename+'.csv'));actual=read(f)
  assert list(existing[0])==list(actual[0]) 
 print('Tags',tags,flush=True)

gather()

