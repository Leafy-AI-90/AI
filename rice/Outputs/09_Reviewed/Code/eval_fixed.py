"""Independent evaluation of fixed checkpoints. No gradients, training or threshold selection."""
from pathlib import Path
import sys
D=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(D.parent/'06_Code'))
from train import readmodel
from net import *
from evaluate_more import agg
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment
from approve import read,sha
old=D.parent/'05_Benchmark';dest=D/'Benchmark'
tags=['encoder','all95','res256','res512']
def model(tag):
 p=(D/'Training' if tag.startswith('res') else D.parent/'04_Models')/tag
 lock=json.loads((p/'locked.json').read_text(encoding='utf-8-sig'))
 assert sha(p/'model.safetensors')==lock['hash']
 return (*readmodel(p/'model.safetensors'),lock['threshold'],512 if tag=='res512' else 256)
def inp(im,side):
 return torch.from_numpy(np.array(im.convert('RGB').resize((side,side),Image.Resampling.BICUBIC))).permute(2,0,1).float()/255
def forward(e,h,x):
 x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
 f=e(pixel_values=x,output_hidden_states=True).hidden_states
 return h([F.pixel_unshuffle(F.avg_pool2d(x,2),2),*f]).sigmoid()
def res(p,n):return F.interpolate(p,size=(n,n),mode='bilinear',align_corners=False)[:,0].numpy()
def metrics(y,pr,grid):
 a,n=label(y,np.ones((3,3)));b,m=label(pr,np.ones((3,3)))
 tab=np.bincount((a*(m+1)+b).ravel(),minlength=(n+1)*(m+1)).reshape(n+1,m+1)
 ar=tab.sum(1)[1:];i=tab[1:,1:];u=ar[:,None]+tab.sum(0)[None,1:]-i
 q=i/np.maximum(u,1);r,c=linear_sum_assignment(q,maximize=True)
 hit=r[q[r,c]>=.5];scale=(grid/128)**2;sm=ar<32*scale;tiny=ar<=4*scale
 tp=int((y&pr).sum());fp=int((~y&pr).sum());fn=int((y&~pr).sum())
 return dict(tp=tp,fp=fp,fn=fn,tn=int((~y&~pr).sum()),regions=n,matched=len(hit),proposed=m,small=int(sm.sum()),small_matched=int(sm[hit].sum()),tiny=int(tiny.sum()),tiny_matched=int(tiny[hit].sum()),IoU=tp/max(1,tp+fn+fp)),[dict(region=j+1,area=int(ar[j]),matched=int(j in hit),best_iou=float(q[j].max(initial=0))) for j in np.flatnonzero(sm)]
@torch.inference_mode()
def score(tag):
 d=ds();rows=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 assert len(rows)==48
 e,h,t,side=model(tag);xy=[d.pair(r) for r in rows]
 X=torch.stack([inp(x,side) for x,_ in xy])
 pred=torch.cat([forward(e,h,x) for x in X.split(4 if side==512 else 8)])
 summary=[];detail=[];region=[]
 for size in (128,512):
  q=res(pred,size)
  if tag in tags[:2] and size==128:
   z=np.load(old/(tag+'.npz'));assert list(z['ids'])==[r['id'] for r in rows]
   print('old max difference',np.max(np.abs(z['probability']-q)));assert np.array_equal(z['probability']>=t,q>=t)
  np.savez_compressed(dest/(tag+'_'+str(size)+'.npz'),ids=[r['id'] for r in rows],pred=q>=t,threshold=t)
  for r,(_,y),p in zip(rows,xy,q):
   gt=np.asarray(y.resize((size,size),Image.Resampling.NEAREST))>127
   a,b=metrics(gt,p>=t,size)
   detail.append(dict(method=tag,grid=size,threshold=t,id=r['id'],role=r['role'],label=r['label'],**a))
   if r['label']=='Blast':region.extend(dict(method=tag,grid=size,id=r['id'],**f) for f in b)
  for role in ['all','primary','challenge','external']:
   for cl in ['Blast','Brownspot']:
    g=[a for a in detail if a['grid']==size and a['label']==cl and role in ('all',a['role'])]
    if not g:continue
    rec=agg(role+'_'+cl,tag,g,cl=='Brownspot')
    rec.update(grid=size,threshold=t,tiny=sum(a['tiny'] for a in g),tiny_hit=sum(a['tiny_matched'] for a in g),unmatched=sum(a['proposed']-a['matched'] for a in g))
    if role=='all' and cl=='Blast':
     if size==128:assert rec['small_count']==116
     print(tag,size,'IoU',round(rec['IoU'],4),'small',rec['small_match'],rec['small_count'],'tiny',rec['tiny_hit'],'unmatched',rec['unmatched'],flush=True)
    summary.append(rec)
 savecsv(dest/(tag+'_results.csv'),summary);savecsv(dest/(tag+'_per_photo.csv'),detail);savecsv(dest/(tag+'_regions.csv'),region)
@torch.inference_mode()
def screen(tag):
 e,h,t,side=model(tag)
 rr=[r for r in read(old/'photo_screen_details.csv') if r['method']=='encoder']
 assert len(rr)==894
 result=[];src=D.parent/'02_Sources/JournalData'
 for j in range(0,len(rr),8):
  inputs=[]
  for r in rr[j:j+8]:
   with Image.open(src/r['path']) as im:
    im.draft('RGB',(480,480));inputs.append(inp(im,side))
  x=torch.stack(inputs)
  pp=res(forward(e,h,x),128)>=t
  for r,p in zip(rr[j:j+8],pp):
   a,_=label(p,np.ones((3,3)))
   largest=int(np.bincount(a.ravel())[1:].max(initial=0))
   result.append(dict(method=tag,id=r['id'],source_label=r['source_label'],path=r['path'],area=int(p.sum()),largest=largest,flag=int(largest>=8)))
  if j%240==0:print(tag,j,flush=True)
 savecsv(dest/(tag+'_screen.csv'),result)
 print(tag,Counter(r['source_label'] for r in result if r['flag']))
if __name__=='__main__':
 for arg in sys.argv[1:]:
  if arg.startswith('screen_'):screen(arg[7:])
  else:score(arg)
