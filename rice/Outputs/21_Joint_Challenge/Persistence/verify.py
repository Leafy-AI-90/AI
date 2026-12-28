from develop import *
import hashlib
from collections import Counter

a=np.zeros((512,512),np.float32)
pair=np.zeros((2,512,512),np.float32)
assert not decide(a,pair)['eligible']
a[0,0]=a[511,511]=.95
pair[:,200,200]=1.
assert decide(a,pair)['veto']
for j,(size,y,x) in enumerate(VIEWS):
    pair[j,y+size-1,x+size-1]=.90
    assert not decide(a,pair)['veto']
    pair[j,y+size-1,x+size-1]=0.
    pair[j,y,x+3]=.901
    assert not decide(a,pair)['veto']
    pair[j,y,x+3]=0.
    pair[j,y,x+4]=1.
    assert decide(a,pair)['veto']
pair[1,0,0]=np.nan
assert not decide(a,pair)['veto']
rows=read(HERE/'development.csv')
counts=Counter()
cases=list()
for row in rows:
    counts[row['role'],row['kind'],float(row['either1'])<float(np.float32(.9))]+=1
assert len(rows)==len({r['index'] for r in rows})==191
for r,im,orig in photos():
    cases.append((r,im,orig))
    if len(cases)==6: break
results=assess_batch([im for r,im,p in cases],[p for r,im,p in cases])
for (r,im,p),row,result in zip(cases,rows,results):
    assert r['index']==row['index'] and abs(float(row['either1'])-result['score'])<1e-5 and not result['veto']
assert assess(cases[0][1],cases[0][2])==results[0]
print(counts)
print(hashlib.sha256((HERE/'persistence.py').read_bytes()).hexdigest())
