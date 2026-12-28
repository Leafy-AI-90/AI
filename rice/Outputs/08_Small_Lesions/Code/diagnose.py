from data import *
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment
import random
root=Path(__file__).resolve().parents[1]
out=root/'Audit'
def read(p):return list(csv.DictReader(open(p,encoding='utf-8-sig')))
def exposure():
 p=root.parent/'04_Models'
 rows=read(p/'encoder/training.csv')
 assert rows==read(p/'all95/training.csv')==[r for r in read(p/'previous/manifest.csv') if r['role']=='fit']
 def groups(c):
  g=defaultdict(list)
  for j,r in enumerate(rows):
   if r['label']==c:g[r['group']].append(j)
  return list(g.values())
 rng=random.Random(123)
 def pick(c):
  g=groups(c)
  while True:
   order=g.copy();rng.shuffle(order)
   for a in order:yield rng.choice(a)
 a,b=pick('Blast'),pick('Brownspot')
 idx=[]
 for _ in range(160):
  idx.extend([next(a) for i in range(4)]+[next(b) for i in range(4)])
 rng=random.Random(123);prior=[]
 for _ in range(6):
  for cl in ('Blast','Brownspot'):
   g=groups(cl);vals=[]
   while len(vals)<48:
    rng.shuffle(g);vals.extend(rng.choice(t) for t in g)
   prior.extend(vals[:48])
  for j in range(96):rng.randrange(4)
 aa=[dict(id=r['id'],source=r['source'],label=r['label'],base_count=prior.count(j),encoder_count=idx[:640].count(j),all95_count=idx.count(j)) for j,r in enumerate(rows)]
 for r in read(p/'all95/checkpoint_coverage.csv'):
  if int(r['selected_exposures']):aa.append(dict(id=r['id'],source=r['source'],label='Blast partial',base_count=0,encoder_count=0,all95_count=int(r['selected_exposures'])))
 for f in ['base_count','encoder_count','all95_count']:
  print(f,Counter(r['label'] for r in aa if r[f]),'including inherited',sum(bool(r[f]+r['base_count']) for r in aa))
 savecsv(out/'training_use.csv',aa)
def run():
 d=ds();tags=['encoder','all95'];bench=root.parent/'05_Benchmark';records=[];pressure=[]
 rr=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 for tag in tags:
  s=np.load(bench/(tag+'.npz'));assert list(s['ids'])==[r['id'] for r in rr]
  t=float(s['threshold'])
  for j,r in enumerate(rr):
   if r['label']!='Blast':continue
   x,y=d.pair(r);q=s['probability'][j]
   a,n=label(np.array(y.resize((128,128),Image.Resampling.NEAREST))>127,np.ones((3,3)))
   orig,tot=label(np.array(y)>127,np.ones((3,3)))
   orig=np.asarray(Image.fromarray(orig.astype('int32')).resize((128,128),Image.Resampling.NEAREST))
   for thr in [t,.5,.25]:
    b,m=label(q>=thr,np.ones((3,3)))
    tab=np.bincount((a*(m+1)+b).ravel(),minlength=(n+1)*(m+1)).reshape(n+1,m+1)
    ar=tab.sum(1)[1:];inter=tab[1:,1:];ious=inter/np.maximum(ar[:,None]+tab.sum(0)[None,1:]-inter,1)
    u,v=linear_sum_assignment(ious,maximize=True);hit=set(u[ious[u,v]>=.5])
    pressure.append(dict(model=tag,id=r['id'],threshold=thr,small_hit=sum(ar[k]<32 for k in hit),total_hit=len(hit),proposed=m,unmatched=m-len(hit),touched=int(((ar<32)&(inter.sum(1)>0)).sum())))
    if thr!=t:continue
    for k in range(n):
     loc=a==k+1
     ov=inter[k].sum();yy,xx=np.where(loc)
     src=sorted(set(orig[loc])-{0})
     records.append(dict(model=tag,id=r['id'],source=r['source'],role=r['role'],threshold=t,region=k+1,area=int(ar[k]),small=int(ar[k]<32),matched=int(k in hit),overlap=int(ov),best_iou=round(float(ious[k].max(initial=0)),5),peak=float(q[loc].max()),nearby_1px=float(q[max(0,yy.min()-1):yy.max()+2,max(0,xx.min()-1):xx.max()+2].max()),x0=xx.min(),y0=yy.min(),x1=xx.max(),y1=yy.max(),native_segments='|'.join(map(str,src)),native_components=tot))
  sm=[r for r in records if r['model']==tag and r['small']]
  print(tag,len(sm),len(set(r['id'] for r in sm)),Counter(r['area'] for r in sm).most_common(5),Counter(r['source'] for r in sm))
  print(Counter(r['id'] for r in sm).most_common(4))
  for lo,hi in [(1,1),(2,4),(5,15),(16,31),(1,31),(32,99999)]:
   g=[r for r in records if r['model']==tag and lo<=r['area']<=hi]
   print(lo,len(g),sum(r['matched'] for r in g),sum(r['overlap']>0 for r in g),sum(r['peak']<.1 for r in g),sum(r['overlap']==0 and r['nearby_1px']>=t for r in g))
  by=Counter((r['id'],r['native_segments']) for r in records if r['model']==tag)
  print('small sharing native source',sum(by[r['id'],r['native_segments']]>1 for r in sm))
  for cut in [t,.5,.25]:
   print(cut,[sum(x[k] for x in pressure if x['model']==tag and x['threshold']==cut) for k in ['small_hit','touched','total_hit','proposed','unmatched']])
 savecsv(out/'regions.csv',records);savecsv(out/'small116.csv',[r for r in records if r['small']]);savecsv(out/'threshold_checks.csv',pressure)
if __name__=='__main__':exposure();run()
