from classify import *
from sklearn.linear_model import LogisticRegression
from paddy import save
from collections import Counter
def read(f):return list(csv.DictReader(open(f)))
def train(x,y):
 m=x.mean(0);s=x.std(0)+1e-5
 model=LogisticRegression(C=20,class_weight='balanced',max_iter=350).fit(norm(x,m,s),y)
 return dict(m=m,s=s,w=model.coef_[0],b=model.intercept_[0])
def score(x,h):return norm(x,h['m'],h['s'])@h['w']+h['b']
if __name__=='__main__':
 O=read('split.csv');L=read('paddy_review.csv')+read('bd_review.csv')+read('reserve.csv')
 R=O+L;X=np.concatenate([np.load(a+'.npy') for a in ['resnet18sel','pdfeatures','bdfeatures','resfeatures']])
 y=np.array([int(r['category'].lower()=='blast') for r in R]);g=np.array([r['block'] for r in R])
 t=np.array([i for i,r in enumerate(R) if r['split']=='train']);v=np.array([i for i,r in enumerate(R) if r['split']=='validation'])
 assert not set(g[t])&set(g[v]);assert len({R[i]['sha'] for i in [*t,*v]})==len(t)+len(v)
 print(len(t),len(v),y[t].sum(),Counter(r['split'] for r in L),flush=True)
 p=np.zeros(len(y))
 small=np.zeros(len(y))
 for i,j in StratifiedGroupKFold(5,shuffle=True,random_state=9).split(X[:2000],y[:2000],g[:2000]):
  small[j]=score(X[j],train(X[i],y[i]))
 small[v]=score(X[v],train(X[:2000],y[:2000]))
 bs=cutoff(y[:2000],small[:2000])
 for i,j in StratifiedGroupKFold(5,shuffle=True,random_state=9).split(X[t],y[t],g[t]):
  p[t[j]]=score(X[t[j]],train(X[t[i]],y[t[i]]))
 b=cutoff(y[t],p[t]);h=train(X[t],y[t]);np.savez('expanded.npz',**h,threshold=b);p[v]=score(X[v],np.load('expanded.npz'))
 res=dict(train=len(t),train_blast=int(y[t].sum()),threshold=b)
 for name,idx in [('oof',t),('original_validation',v[v<len(O)]),('paddy_validation',v[v>=len(O)]),('combined_validation',v)]:
  res[name]=metrics(y[idx],p[idx],b)
  if name!='oof':res['control_2000_'+name]=metrics(y[idx],small[idx],bs)
 print(res);json.dump(res,open('expanded_metrics.json','w'),indent=2)
 save('expanded_predictions.csv',[dict(id=R[i]['id'],split=R[i]['split'],blast=y[i],score=p[i],prediction=int(p[i]>=b)) for i in [*t,*v]])
