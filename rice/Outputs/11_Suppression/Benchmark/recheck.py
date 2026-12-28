from pathlib import Path
import sys,hashlib,json,csv,collections,time
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest
from data import ds,savecsv,Counter,Image,np
here=Path(__file__).resolve().parent
root=here.parent;out=root.parent;prior=out/'10_Round2';B=prior/'Benchmark'
sys.path.insert(0,str(prior/'Code'))
import policy
sys.path.insert(0,str(root/'Engine'))
import candidates
def read(p):
 with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def maps(group):
 ids=None;arr=[]
 for m in ('res512','res256'):
  path=prior/'Maps'/(m+'_'+group+'.npy')
  keys=json.loads(path.with_suffix('.json').read_text())['ids']
  assert ids is None or ids==keys
  ids=keys;arr.append(np.load(path,mmap_mode='r'))
 assert len(set(ids))==len(ids)
 return ids,*arr
def score(y,p,n):
 a,na=label(y,np.ones((3,3)));b,nb=label(p,np.ones((3,3)))
 counts=np.bincount((a*(nb+1)+b).ravel(),minlength=(na+1)*(nb+1)).reshape(na+1,nb+1)
 yt=counts.sum(1)[1:];pt=counts.sum(0)[1:]
 ii=counts[1:,1:];q=ii/np.maximum(yt[:,None]+pt[None,:]-ii,1)
 u,v=linear_sum_assignment(q,maximize=True)
 ok=q[u,v]>=.5
 hit=np.zeros(na,bool);hit[u[ok]]=True
 miss=np.ones(nb,bool);miss[v[ok]]=False
 seg=pt[miss];area=(n/128)**2
 sm=yt<32*area;ti=yt<=4*area
 rec=dict(tp=int(ii.sum()),fp=int((p&~y).sum()),fn=int((y&~p).sum()),regions=na,matched=int(hit.sum()),proposed=nb,small=int((hit&sm).sum()),tiny=int((hit&ti).sum()),total_small=int(sm.sum()),total_tiny=int(ti.sum()),unmatched=len(seg),one=int((seg==1).sum()),four_or_fewer=int((seg<=4).sum()),flag=int(pt.max(initial=0)>=8))
 return rec,{int(k+1):(int(yt[k]),int(hit[k])) for k in np.flatnonzero(sm)},seg.tolist()
def summarize(rows):
 b=[r for r in rows if r['label']=='Blast'];neg=[r for r in rows if r['label']=='Brownspot']
 def s(k,g=b):return sum(r[k] for r in g)
 def iou(g):return s('tp',g)/max(1,sum(s(k,g) for k in ['tp','fp','fn']))
 out=dict(model=b[0]['model'],grid=b[0]['grid'],threshold=.9,**{k:s(k) for k in ['small','total_small','tiny','total_tiny','matched','regions','unmatched']},pooled_iou=iou(b))
 for part in ['primary','challenge','external']:out[part]=iou([r for r in b if r['role']==part])
 out['brown']=s('tp',neg)/(s('tp',neg)+s('fn',neg))
 return out
def extras():
 vetoes=[];lookup={}
 for path in sorted((root/'Engine').glob('*vetoes*.csv')):
  rows=read(path);extra=[k for k in rows[0] if k not in ['group','id']]
  assert not set(extra)&(set(candidates.policies)|{'guard_control'}|set(vetoes))
  vetoes+=extra
  for r in rows:lookup.setdefault((r['group'],r['id']),{}).update({k:bool(int(r[k])) for k in extra})
  assert len(set((r['group'],r['id']) for r in rows))==len(rows) and all(int(r[k]) in (0,1) for r in rows for k in extra)
  for group in ('screen','benchmark'):
   assert {i for g,i in lookup if g==group}==set(maps(group)[0])
 return vetoes,lookup
def evaluate(names):
 vetoes,lookup=extras()
 debris=['debris','bright_union_debris','light_only_debris']
 debris_cache={}
 for group,side in [('benchmark',128),('benchmark',512),('screen',128)]:
  idx=maps(group)[0]
  q=np.load(root/'Engine'/f'debris_{group}_{side}.npy',mmap_mode='r')
  assert q.dtype==bool and q.shape==(len(idx),side,side)
  debris_cache[group,side]=dict(zip(idx,q))
 def apply(group,batchids,xx,zz,side,base):
  s=candidates.masks(xx,zz,side,names+['guard'])
  assert np.array_equal(s.pop('guard'),base)
  assert set(s)==set(names)
  for tag in vetoes:
   veto=np.array([lookup[group,uid][tag] for uid in batchids])
   s[tag]=base&~veto[:,None,None]
  cut=np.stack([debris_cache[group,side][uid] for uid in batchids])
  s['debris']=base&~cut
  for k in ['bright_union','light_only']:s[k+'_debris']=s[k]&~cut
  return s
 d=ds();rows=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 keys,o,c=maps('benchmark');assert [r['id'] for r in rows]==keys and len(keys)==48
 ids,x,z=maps('screen');ref=read(out/'09_Reviewed/Benchmark/res512_screen.csv')
 assert [r['id'] for r in ref]==ids and len(ids)==894
 assert Counter(r['source_label'] for r in ref)==dict(Healthy=420,Blast=474)
 old={r['id']:int(r['without_new']) for r in read(B/'guard_control.csv') if r['group']=='screen'}
 priorhits={(int(r['grid']),r['id'],int(r['region'])):int(r['guard']) for r in read(B/'paired_regions.csv')}
 target=['guard_control']+list(names)+vetoes+debris
 scr=[];detail=[];overview=[];fragments=[];pair=[];summ=[];screens=[]
 for j in range(0,len(ids),12):
  xx=x[j:j+12];zz=z[j:j+12]
  a0=np.stack([policy.masks(i,i,k,128,['guard'])['guard'] for i,k in zip(xx,zz)])
  results=apply('screen',ids[j:j+12],xx,zz,128,a0)
  for i,uid in enumerate(ids[j:j+12]):
   for tag,batch in {'guard_control':a0,**results}.items():
    a=batch[i];assert a.dtype==bool and a.shape==(128,128)
    lab,num=label(a,np.ones((3,3)));largest=int(np.bincount(lab.ravel())[1:].max(initial=0));flag=int(largest>=8)
    if tag=='guard_control':assert flag==old[uid]
    scr.append(dict(method=tag,id=uid,label=ref[j+i]['source_label'],flag=flag,previous=old[uid],change=flag-old[uid],largest=largest,pixels=int(a.sum())))
 for tag in target:
  for cl in ['Healthy','Blast']:
   sub=[r for r in scr if r['method']==tag and r['label']==cl]
   f=sum(r['flag'] for r in sub);n=len(sub);lost=sum(r['change']==-1 for r in sub);added=sum(r['change']==1 for r in sub)
   screens.append(dict(method=tag,label=cl,n=n,flagged=f,frac=f/n))
   summ.append(dict(method=tag,label=cl,retained=f-added,lost=lost,added=added,paired_exact_p=float(binomtest(added,added+lost).pvalue) if added+lost else 1.0))
   print(tag,cl,f,'lost',lost,'added',added,flush=True)
 savecsv(here/'per_screen.csv',scr);savecsv(here/'paired_screen.csv',summ)
 savecsv(here/'new_screen.csv',screens)
 yy=[d.pair(r)[1] for r in rows]
 for n in (128,512):
  pred={k:[] for k in target};unmatched={k:[] for k in target}
  for j in range(0,len(keys),4):
   xx=o[j:j+4];zz=c[j:j+4]
   a0=np.stack([policy.masks(i,i,k,n,['guard'])['guard'] for i,k in zip(xx,zz)])
   results=apply('benchmark',keys[j:j+4],xx,zz,n,a0)
   for i,r in enumerate(rows[j:j+4]):
    y=np.array(yy[j+i].resize((n,n),Image.Resampling.NEAREST))>127
    cache={}
    for k,batch in {'guard_control':a0,**results}.items():
     p=batch[i];assert p.shape==y.shape and p.dtype==bool
     pred[k].append(p)
     h=hashlib.sha256(p.tobytes()).digest()
     if h not in cache:cache[h]=score(y,p,n)
     rec,targets,seg=cache[h]
     detail.append(dict(model=k,grid=n,id=r['id'],label=r['label'],role=r['role'],**rec))
     if r['label']=='Blast':
      unmatched[k].extend(seg)
      if k=='guard_control':
       changes={f:dict(grid=n,id=r['id'],region=f,area=a,guard_control=b) for f,(a,b) in targets.items()}
       for f,(a,b) in targets.items():assert b==priorhits[n,r['id'],f]
      else:
       for f,(a,b) in targets.items():changes[f][k]=b
    if r['label']=='Blast':pair.extend(changes.values())
  for k in target:
   rr=[r for r in detail if r['model']==k and r['grid']==n]
   s=summarize(rr);overview.append(s)
   assert s['total_small']==(116 if n==128 else 133)
   a=unmatched[k];worst=max((r for r in rr if r['label']=='Blast'),key=lambda r:r['unmatched'])
   fragments.append(dict(tag=k,grid=n,total=len(a),one=a.count(1),four_or_fewer=sum(v<=4 for v in a),median=float(np.median(a)) if a else 0,most=worst['id'],peak=worst['unmatched']))
   print(n,k,'small',s['small'],'lost',sum(v['guard_control'] and not v[k] for v in pair if v['grid']==n),'tiny',s['tiny'],'unmatched',s['unmatched'],'IoU',round(s['pooled_iou'],5),flush=True)
   np.savez_compressed(here/(k+'_'+str(n)+'.npz'),ids=keys,pred=np.stack(pred[k]))
 savecsv(here/'new_scores.csv',overview);savecsv(here/'per_image.csv',detail);savecsv(here/'new_fragments.csv',fragments);savecsv(here/'paired_regions.csv',pair)
if __name__=='__main__':evaluate([k for k in candidates.policies if k!='guard'])

