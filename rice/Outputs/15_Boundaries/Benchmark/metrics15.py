"""Pooled mask, boundary and connected-component comparisons."""
from common15 import *
from scipy.ndimage import binary_erosion
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from itertools import combinations
conn=np.ones((3,3),bool)
def edge(a):return a&~binary_erosion(a,structure=conn,border_value=0)
def f1(p,r):return 2*p*r/(p+r) if p+r else 0.
def div(x,y):return x/y if y else 0.
def near(a,b,d):
 if not len(a) or not len(b):return 0
 dist=cKDTree(b).query(a,k=1,distance_upper_bound=d+.001)[0]
 return int((dist<=d).sum())
def measure(y,p,n):
 a,k=label(y,conn);b,l=label(p,conn)
 tab=np.bincount((a*(l+1)+b).ravel(),minlength=(k+1)*(l+1)).reshape(k+1,l+1)
 areas=tab.sum(1)[1:];pred=tab.sum(0)[1:]
 overlap=tab[1:,1:];touch=overlap>0
 iou=overlap/np.maximum(areas[:,None]+pred[None,:]-overlap,1)
 u,v=linear_sum_assignment(iou,maximize=True)
 ok=iou[u,v]>=.5
 hit=np.zeros(k,bool);hit[u[ok]]=True
 miss=np.ones(l,bool);miss[v[ok]]=False
 sizes=pred[miss];small=areas<32*(n//128)**2;tiny=areas<=4*(n//128)**2
 split=touch.sum(1)
 merged=touch.sum(0)>=2
 pairs=set()
 for idx in np.flatnonzero(merged):
  pairs.update(combinations((np.flatnonzero(touch[:,idx])+1).tolist(),2))
 hole=label(np.pad(~p,1,constant_values=True))[1]-1
 yb=edge(y);pb=edge(p)
 ay=np.argwhere(yb);ap=np.argwhere(pb)
 m=dict(tp=int((p&y).sum()),fp=int((p&~y).sum()),fn=int((y&~p).sum()),regions=k,proposed=l,matched=int(hit.sum()),small=int((hit&small).sum()),tiny=int((hit&tiny).sum()),total_small=int(small.sum()),total_tiny=int(tiny.sum()),unmatched=len(sizes),one=int((sizes==1).sum()),four_or_fewer=int((sizes<=4).sum()),splits=int((split>=2).sum()),merges=int(merged.sum()),holes=hole,pred_edge=len(ap),ref_edge=len(ay),pred_near=near(ap,ay,n//128),ref_near=near(ay,ap,n//128),exact_edge=int((pb&yb).sum()),flag=int(pred.max(initial=0)>=8))
 ids=[dict(region=i+1,area=int(areas[i]),small=int(small[i]),tiny=int(tiny[i]),matched=int(hit[i]),touches=int(split[i]),covered=int(overlap[i].sum()),best_iou=float(iou[i].max(initial=0))) for i in range(k)]
 return m,ids,pairs,sizes.tolist()
def pool(rr):
 m=r11.summarize(rr)
 b=[v for v in rr if v['label']=='Blast']
 def total(k):return sum(r[k] for r in b)
 for k in ['tp','fp','fn','one','four_or_fewer','splits','merges','holes','pred_edge','ref_edge','pred_near','ref_near','exact_edge','lost_pixels','new_pixels','extra_removed','extra_added','lost_matches','new_matches','lost_small','lost_tiny','new_merges','new_splits','resolved_splits','lost_coverage']:m[k]=total(k)
 m['precision']=div(m['tp'],m['tp']+m['fp']);m['recall']=div(m['tp'],m['tp']+m['fn'])
 m['edge_precision']=div(m['pred_near'],m['pred_edge']);m['edge_recall']=div(m['ref_near'],m['ref_edge'])
 m['edge_f1']=f1(m['edge_precision'],m['edge_recall'])
 m['exact_f1']=div(2*m['exact_edge'],m['ref_edge']+m['pred_edge'])
 return m
def selfcheck():
 for n in (128,512):
  a=np.zeros((n,n),bool);a[10:30,10:30]=True
  perfect=measure(a,a,n)[0]
  assert perfect['matched']==1 and perfect['exact_edge']==perfect['pred_edge']==perfect['ref_edge']==76
  b=a.copy();b[12:15,12:15]=False
  assert measure(a,b,n)[0]['holes']==1
  b=a.copy();b[20,:]=False
  assert measure(a,b,n)[0]['splits']==1 and measure(b,a,n)[2]=={(1,2)}
  b=np.roll(a,n//128,axis=0);x=measure(a,b,n)[0]
  assert x['pred_near']==76 and x['ref_near']==76
  c=measure(a,np.zeros_like(a),n)[0];assert not c['pred_edge'] and not c['ref_near'] and not c['matched']
  assert measure(np.zeros_like(a),a,n)[0]['unmatched']==1

