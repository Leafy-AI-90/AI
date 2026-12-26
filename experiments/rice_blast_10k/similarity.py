import numpy as np,csv,json
from classify import metrics
def read(f):return list(csv.DictReader(open(f)))
L=read('paddy_review.csv')
u=np.array([int(r['phash'],16) for r in L if r['split']=='train'],np.uint64)
preds={r['id']:r for r in read('expanded_predictions.csv')}
val=[r for r in L if r['split']=='validation']
D=np.array([np.bitwise_count(u^np.uint64(int(r['phash'],16))).min() for r in val])
b=json.load(open('expanded_metrics.json'))['threshold']
Y=np.array([int(preds[r['id']]['blast']) for r in val])
P=np.array([float(preds[r['id']]['score']) for r in val])
result={}
for h in [10,12,14,16]:
 i=D>h
 if len(set(Y[i]))==2:result[h]=dict(n=int(i.sum()),**metrics(Y[i],P[i],b))
print(result);json.dump(result,open('similarity.json','w'),indent=2)
