from paddy import *
def read(f):return list(csv.DictReader(open(f)))
O=read('split.csv');L=read('pdpool.csv');B=read('bdpool.csv')
H={}
for line in open('pdhold.txt'):
 j,*h=map(int,line.split());assert j not in H;H[j]=set(h)
assert len(H)==23
rng=np.random.default_rng(391);blocks=sorted(set(r['block'] for r in L));val=set(rng.choice(blocks,round(.04*len(blocks)),replace=False))
for i,r in enumerate(L):
 r.update(sheet=i//400,tile=i%400,split='hold' if i%400 in H[i//400] else 'validation' if r['block'] in val else 'train')
for i,r in enumerate(B):
 r.update(sheet=i//400+20,tile=i%400,split='hold' if i%400 in H[i//400+20] else 'train')
V={r['id']:r for r in read('reserve.csv')}
S=[]
for r in read('review.csv'):
 if r['choice']=='reserve':
  b=V[r['id']];b.update(sheet=r['sheet'],tile=r['tile'],split='train');S.append(b)
P=L+B+S
v=np.array([int(str(imagehash.phash(Image.open('photos/'+r['id']+'.jpg'))),16) for r in O+P if r['split']=='validation'],np.uint64)
for r in P:
 if r['split']=='train' and np.bitwise_count(v^np.uint64(int(r['phash'],16))).min()<=10:r['split']='similar_hold'
print(collections.Counter(r['split'] for r in P),collections.Counter((r['category'],r['split']) for r in L if r['split']=='validation'))
print(len(set(r['sha'] for r in O+P)),len(O+P))
save('paddy_review.csv',L);save('bd_review.csv',B);save('reserve.csv',S)
