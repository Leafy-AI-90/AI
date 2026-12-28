"""No held-out files enter preprocessing or fitting."""
from prep import *
data=here.parent/'Data'
def train_additions():
 rows=read(data/'manifest.csv')
 train=[r for r in rows if r['split']=='train']
 assert train and not {r['group'] for r in train}&{r['group'] for r in rows if r['split']!='train'}
 hashes={r['sha'] for r in read(here/'legacy.csv')}
 assert len({r['sha256'] for r in train})==len(train)
 e,h=ref.old.load_arm('A')[:2]
 bags=[];info=[]
 for r in train:
  assert r['label'].lower() in {'healthy','normal'} and r['sha256'] not in hashes
  path=data/r['path']
  assert sha(path)==r['sha256']
  im=ref.read_rgb(path)
  with torch.inference_mode():
   a=ref.old.forward(e,h,ref.old.inp(im,512)[None])[0,0].numpy()
  x,j=prepare_bag(dict(id=r['id'],kind='Healthy',role='new',sha=r['sha256']),frame(im),a)
  bags.append(x);info.append(j)
 np.save(here/'new.npy',np.concatenate(bags))
 save(here/'new.csv',info)
 print('new',len(info),sum(j['peak']>=.90 for j in info))
if __name__=='__main__':train_additions()
