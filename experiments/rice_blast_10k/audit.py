from paddy import *
from collections import Counter
def read(f):return list(csv.DictReader(open(f)))
R=[]
for f in ['split','paddy_review','bd_review','reserve']:
 for r in read(f+'.csv'):
  if r['split'] not in ['train','validation']:continue
  r['photo_sha']=hashlib.sha256(Path('photos/'+r['id']+'.jpg').read_bytes()).hexdigest()
  r['source']=r['id'][:2];r['blast']=int(r['category'].lower()=='blast')
  R.append({k:r[k] for k in 'id source category blast split block file sha photo_sha'.split()})
for k in ['id','sha','photo_sha','block']:
 a=Counter(r[k] for r in R if r['split']=='train');b=Counter(r[k] for r in R if r['split']=='validation')
 print(k,len(a),len(b),len(a.keys()&b.keys()))
 assert not a.keys()&b.keys()
save('training_manifest.csv',R)
print(Counter((r['source'],r['split']) for r in R))
