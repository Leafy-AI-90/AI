"""Additional checks on the 48 benchmark and 28 archive photos. No training."""
from fixed import *
import io
sys.path[:0]=[str(O/'06_Code/core'),str(O/'11_Suppression/Engine')]
from data import ds
from infer import filtered
sys.path.append(str(O/'33_Pair_Trial'))
import pair_data as pair
def check():
 root=O/'20_Multileaf'
 data=ds()
 bench=[r for r in data.rows if r['role'] in ('primary','challenge','external')]
 manifest={r['id']:r for r in read(root/'Data/manifest.csv') if r['split']!='train'}
 controls=[r for r in read(root/'Benchmark/controls.csv') if r['group']=='benchmark']+read(root/'Benchmark/held_controls.csv')
 maps=O/'15_Boundaries/Maps'
 ca,cc=[np.load(maps/f'{x}_benchmark.npy') for x in ('A','context')]
 assert len(controls)==76
 ref=defaultdict(list)
 for r in read(D/'Regions/regions.csv'):
  if r['group']!='screen':ref[r['id']].append(int(r['area']))
 records=[];ff=[];region=[];label=[]
 for i,q in enumerate(controls):
  u=q['id']
  if i<48:
   assert u==bench[i]['id']
   im=decode(io.BytesIO(data.read(bench[i]['photo'])))
   a,c=ca[i],cc[i]
  else:
   im=decode(root/'Data'/manifest[u]['path'])
   path=root/'Benchmark/Cache'/(u+'.npz')
   assert sha(path)==q['cache']
   with np.load(path) as z:a,c=z['a'],z['c']
  assert hashlib.sha256(im.tobytes()).hexdigest()==q['rgb_sha']
  if q['joint_veto']=='0':continue
  rgb=compact(im)
  lm=proposals(filtered(a,c,im,128)[0])
  assert np.bincount(lm.ravel())[1:].tolist()==ref[u]
  for j in range(1,lm.max()+1):
   label.append(u)
   region.append(pair.features(*pair.view(rgb,lm==j)))
  records.append(u)
  ff.append(features(rgb,lm,a,c))
 assert len(ff)==49
 np.savez(H/'external.npz',ids=records,features=ff,region_id=label,regions=region)
 print('additional controls',len(controls),len(ff),len(region))
if __name__=='__main__':check()
