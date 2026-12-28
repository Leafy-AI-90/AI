from approve import *
from scipy.ndimage import label,binary_erosion
from scipy.optimize import linear_sum_assignment
from data import ds
from PIL import ImageDraw,ImageFont
dest=root/'Benchmark'
d=ds();rr=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
scores=read(dest/'comparison.csv')
by=collections.defaultdict(list);records=[];seen=[]
for r in rr:
 if r['label']=='Blast':seen.append(d.pair(r))
for score in scores:
 grid=int(score['grid']);tag=score['model']
 z=np.load(dest/(tag+'_'+str(grid)+'.npz'));assert list(z['ids'])==[r['id'] for r in rr]
 cc=[];count=0
 for j,r in enumerate(rr):
  if r['label']!='Blast':continue
  x,y=seen[count];count+=1
  p=z['pred'][j]
  gt=np.array(y.resize((grid,grid),Image.Resampling.NEAREST))>127
  a,n=label(gt,np.ones((3,3)));b,m=label(p,np.ones((3,3)))
  tab=np.bincount((a*(m+1)+b).ravel(),minlength=(n+1)*(m+1)).reshape(n+1,m+1)
  area=tab.sum(0)[1:];i=tab[1:,1:]
  q=i/np.maximum(tab.sum(1)[1:,None]+area[None,:]-i,1)
  u,v=linear_sum_assignment(q,maximize=True)
  misses=np.ones(m,dtype=bool);misses[v[q[u,v]>=.5]]=False
  cc.extend(area[misses]);by[(tag,grid)].append((int(misses.sum()),r['id'],x,p,gt))
 assert len(cc)==int(score['unmatched'])
 s=sorted(by[(tag,grid)],reverse=True,key=lambda x:x[0])
 records.append(dict(tag=tag,grid=grid,total=len(cc),one=cc.count(1),four_or_fewer=sum(i<=4 for i in cc),median=float(np.median(cc)),most=s[0][1],peak=s[0][0]))
print(records[-1])
save(dest/'fragments.csv',records)
n=300
sheet=Image.new('RGB',(4*n,4*(n+30)),'#142133');dr=ImageDraw.Draw(sheet)
for j,(_,uid,img,p,gt) in enumerate(sorted(by[('res512',512)],key=lambda r:-r[0])[:4]):
 for col,k in enumerate(['Reference','res256','res512','res512']):
  size=128 if col==2 else 512
  m=gt if col==0 else next(v[3] for v in by[k,size] if v[1]==uid)
  x=np.array(img.resize((512,512)))
  m=np.asarray(Image.fromarray(m).resize((512,512),Image.Resampling.NEAREST))
  x[m^binary_erosion(m)]=[0,255,255] if col==0 else [255,6,110]
  sheet.paste(Image.fromarray(x).resize((n-2,n-2)),(col*n,j*(n+30)+27))
  dr.text((col*n+4,j*(n+30)+3),uid+'   '+k+' / '+str(size),font=ImageFont.truetype('arialbd.ttf',14),fill='white')
sheet.save(dest/'fragments.jpg',quality=96,subsampling=0)
