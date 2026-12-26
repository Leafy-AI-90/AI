import csv,numpy as np,json
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_curve,roc_auc_score,confusion_matrix
def norm(x,m,s):
 z=np.clip((x-m)/s,-6,6)
 return z/np.maximum(1e-7,np.linalg.norm(z,axis=1,keepdims=True))
def kernel(x,z):return np.exp(1.5*(x@z.T-1))
def fit(x,y):
 m=x.mean(0);s=x.std(0)+1e-5;z=norm(x,m,s)
 w=np.linalg.solve(kernel(z,z)+np.diag(.16*np.bincount(y)[y]/len(y)),2*y-1)
 return dict(m=m,s=s,z=z,w=w)
def predict(x,p):return kernel(norm(x,p['m'],p['s']),p['z'])@p['w']
def cutoff(y,p):
 f,t,b=roc_curve(y,p)
 return float(b[np.argmax(t-f)])
def metrics(y,p,b):
 tn,fp,fn,tp=confusion_matrix(y,p>=b).ravel().tolist()
 return dict(tp=tp,fn=fn,fp=fp,tn=tn,accuracy=(tn+tp)/len(y),recall=tp/(tp+fn),specificity=tn/(tn+fp),precision=tp/max(1,tp+fp),balanced=(tp/(tp+fn)+tn/(tn+fp))/2,auc=float(roc_auc_score(y,p)))
if __name__=='__main__':
 R=list(csv.DictReader(open('split.csv')));n=2000
 y=np.array([int(r['category']=='Blast') for r in R]);g=[r['block'] for r in R[:n]]
 scores={};results={}
 for a in ['mobile','resnet18','efficientnet_b0']:
  x=np.load(a+'sel.npy');p=np.zeros(len(y))
  for i,j in StratifiedGroupKFold(5,shuffle=True,random_state=9).split(x[:n],y[:n],g):
   p[j]=predict(x[j],fit(x[i],y[i]))
  h=fit(x[:n],y[:n]);np.savez(a+'.npz',**h);p[n:]=predict(x[n:],np.load(a+'.npz'));scores[a]=p
 scores['mean']=np.mean(list(scores.values()),0)
 for a,p in scores.items():
  b=cutoff(y[:n],p[:n]);results[a]=dict(threshold=b,oof=metrics(y[:n],p[:n],b),validation=metrics(y[n:],p[n:],b))
 winner=max(results,key=lambda k:results[k]['oof']['balanced'])
 print(winner,results);json.dump(dict(selected=winner,models=results),open('metrics.json','w'),indent=2)
 with open('predictions.csv','w') as f:
  w=csv.writer(f);w.writerow(['id','split','blast',*scores]);w.writerows([r['id'],r['split'],y[i],*[p[i] for p in scores.values()]] for i,r in enumerate(R))
