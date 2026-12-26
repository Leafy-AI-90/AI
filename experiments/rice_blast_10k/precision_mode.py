import csv,json,numpy as np
from classify import metrics
from sklearn.metrics import precision_recall_curve
R=list(csv.DictReader(open('expanded_predictions.csv')))
y=np.array([int(r['blast']) for r in R]);s=np.array([float(r['score']) for r in R])
t=np.array([r['split']=='train' for r in R])
p,r,b=precision_recall_curve(y[t],s[t]);cut=float(b[np.argmax(2*p[:-1]*r[:-1]/(p[:-1]+r[:-1]+1e-12))])
m={'threshold':cut}
for k,i in [('oof',t),('validation',~t),('original',~t&np.array([not r['id'].startswith('PD') for r in R])),('paddy',~t&np.array([r['id'].startswith('PD') for r in R]))]:m[k]=metrics(y[i],s[i],cut)
print(m);json.dump(m,open('f1.json','w'),indent=2)
