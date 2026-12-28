from check import *
from scipy.sparse.csgraph import connected_components
from datetime import datetime
rows=read('review.csv')
a=np.load('sim.npy')
def stamp(r):
 t=''.join(re.findall('[0-9]',Path(r['photo']).stem))[:14]
 return int(datetime.strptime(t,'%Y%m%d%H%M%S').timestamp())
times=np.array([stamp(r) for r in rows])
g=np.array([float(r['green']) for r in rows])
good=np.array([r['match_sha']=='0' and float(r['ref_corr'])<.9 for r in rows])&(g>.045)&(g<.8)
nc,ix=connected_components(a>=.90)
print('eligible groups',sum(good),nc,len(set(ix[good])))
score=np.minimum(g,.28)-np.array([float(r['ref_corr']) for r in rows])*.15
selected=[]
for j in range(210):
 valid=good.copy()
 if selected:
  valid&=(np.abs(times[:,None]-times[selected]).min(1)>=10)&(~np.isin(ix,ix[selected]))&(a[:,selected].max(1)<.85)
  score1=score-a[:,selected].max(1)*.35
 else:score1=score
 if not valid.any():break
 k=np.where(valid,score1,-9).argmax();selected.append(k)
print('n',len(selected),'nearest',a[np.ix_(selected,selected)].max())
for i,r in enumerate(rows):r.update(group=int(ix[i]),stamp=int(times[i]),eligible=int(good[i]))
write('cluster.csv',rows)
pick=[rows[i] for i in selected];write('shortlist.csv',pick);grid(pick,'shortlist',165,8,7)
