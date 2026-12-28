from check import *
old=out/'12_Augmentation/Healthy'
rows=read(old/'cluster.csv');prior=read(old/'train.csv');examined=read(old/'reviewed.csv')
a=np.load(old/'sim.npy')
times=np.array([int(r['stamp']) for r in rows]);ix=np.array([int(r['group']) for r in rows])
orig=[i for i,r in enumerate(rows) if r['id']in {k['id'] for k in prior}]
assert len(orig)==132
blacklist={r['id'] for r in examined if r['reason'] and r['reason']!='unused'}
assert max(float(r['ref_corr']) for r in read(old/'validation_all_unique.csv') if r['chosen']=='1')<.9
assert not {r['sha256'] for r in read(old/'validation_all_unique.csv')}&{r['sha256']for r in rows}
bad=np.array([not int(r['eligible']) or r['id'] in blacklist for r in rows])
for gap in (10,8,6,5):
 picks=orig.copy()
 for i in np.argsort(times):
  if bad[i] or ix[i] in ix[picks] or min(abs(times[picks]-times[i]))<gap or max(a[i,picks])>=.85:continue
  picks.append(i)
 print(gap,len(picks)-132)
 if gap==8:
  chosen=[rows[i] for i in picks[132:]]
  for i,r in zip(picks[132:],chosen):
   r['min_time']=int(min(abs(times[[k for k in picks if k!=i]]-times[i])))
   r['max_corr']=float(a[i,picks].max())
  write('pool.csv',chosen);grid(chosen,'review',142,10,8)
