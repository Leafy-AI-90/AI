from policy import *
from pathlib import Path
from data import *
import sys
from scipy.optimize import linear_sum_assignment
R=Path(__file__).resolve().parents[1]
B=R/'Benchmark';M=R/'Maps';P=R.parent/'09_Reviewed/Benchmark'
def read(path):
 with open(path,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def maps_for(group):
 maps=[];order=None
 for tag in ['update','res512','res256']:
  p=M/(tag+'_'+group+'.npy')
  ids=json.loads(p.with_suffix('.json').read_text())['ids']
  assert order is None or ids==order
  order=ids;maps.append(np.load(p,mmap_mode='r'))
 return order,maps
def count(y,pr,grid):
 a,ar=regions(y);b,area=regions(pr);n=len(ar)-1;m=len(area)-1
 tab=np.bincount((a*(m+1)+b).ravel(),minlength=(n+1)*(m+1)).reshape(n+1,m+1)
 i=tab[1:,1:];iou=i/np.maximum(ar[1:,None]+area[None,1:]-i,1)
 r,c=linear_sum_assignment(iou,maximize=True);ok=iou[r,c]>=.5
 hit=np.zeros(n,dtype=bool);hit[r[ok]]=True
 missed=np.ones(m,dtype=bool);missed[c[ok]]=False
 fragments=area[1:][missed]
 t=ar[1:];scale=(grid/128)**2;sm=t<32*scale;tiny=t<=4*scale
 rec=dict(tp=int(i.sum()),fp=int(tab[0,1:].sum()),fn=int(tab[1:,0].sum()),regions=n,matched=int(hit.sum()),proposed=m,small=int((sm&hit).sum()),total_small=int(sm.sum()),tiny=int((tiny&hit).sum()),total_tiny=int(tiny.sum()),unmatched=len(fragments),one=int((fragments==1).sum()),four_or_fewer=int((fragments<=4).sum()))
 return rec,[dict(region=int(k+1),area=int(t[k]),matched=int(hit[k])) for k in np.where(sm)[0]],fragments.tolist()
def summarize(rr,tag,grid):
 g=[r for r in rr if r['label']=='Blast'];neg=[r for r in rr if r['label']=='Brownspot']
 def s(k,grp=g):return sum(int(r[k]) for r in grp)
 def jac(grp):return s('tp',grp)/max(1,s('tp',grp)+s('fp',grp)+s('fn',grp))
 summary=dict(model=tag,grid=grid,threshold=.9,**{k:s(k) for k in ['small','total_small','tiny','total_tiny','matched','regions','unmatched']},pooled_iou=jac(g))
 for role in ['primary','challenge','external']:summary[role]=jac([r for r in g if r['role']==role])
 summary['brown']=s('tp',neg)/max(1,s('tp',neg)+s('fn',neg))
 return summary
def bench(group):
 ids,maps=maps_for(group)
 d=ds();rs=[r for r in d.rows if r['role'] in (['dev'] if group=='dev' else ['primary','challenge','external'])]
 assert [r['id'] for r in rs]==ids
 folder=R/'Calibration' if group=='dev' else B
 allscores=[];frags=[];changes=[];per=[]
 for grid in (128,512):
  result={k:[] for k in variants};fr={k:[] for k in variants}
  if group=='benchmark':
   for tag,m in [('res512',maps[1]),('res256',maps[2])]:
    z=np.load(P/(tag+'_'+str(grid)+'.npz'));th=float(z['threshold'])
    if grid==128 or tag=='res512':
     ref=np.stack([project(p,grid)>=th for p in m]);assert np.array_equal(ref,z['pred'])
  for j,r in enumerate(rs):
   gt=np.asarray(d.pair(r)[1].resize((grid,grid),Image.Resampling.NEAREST))>127
   predictions=masks(*(p[j] for p in maps),grid)
   for k,pr in predictions.items():
    result[k].append(pr)
    info,sm,segments=count(gt,pr,grid)
    per.append(dict(model=k,grid=grid,id=r['id'],role=r['role'],label=r['label'],**info))
    if r['label']=='Blast':
     fr[k]+=segments
     changes.extend(dict(model=k,grid=grid,id=r['id'],**v) for v in sm)
  for tag in variants:
   chunk=[r for r in per if r['model']==tag and r['grid']==grid]
   a=summarize(chunk,tag,grid);allscores.append(a)
   c=[r for r in chunk if r['label']=='Blast'];worst=max(c,key=lambda r:r['unmatched'])
   frags.append(dict(tag=tag,grid=grid,total=a['unmatched'],one=fr[tag].count(1),four_or_fewer=sum(v<=4 for v in fr[tag]),median=float(np.median(fr[tag])) if fr[tag] else 0,most=worst['id'],peak=worst['unmatched']))
   print(group,grid,tag,a['small'],a['tiny'],a['unmatched'],round(a['pooled_iou'],4),round(a['brown'],4),flush=True)
   if group=='benchmark':
    assert a['total_small']==(116 if grid==128 else 133)
    np.savez_compressed(folder/(tag+'_'+str(grid)+'.npz'),pred=np.stack(result[tag]),ids=ids)
 savecsv(folder/'new_scores.csv',allscores);savecsv(folder/'new_fragments.csv',frags)
 savecsv(folder/'per_image.csv',per);savecsv(folder/'small_regions.csv',changes)
 if group=='benchmark':
  delta=[]
  for grid in ['128','512']:
   past=[r for r in read(P/'res512_regions.csv') if r['grid']==grid]
   after={tag:[v for v in changes if v['grid']==int(grid) and v['model']==tag] for tag in variants}
   for j,s in enumerate(past):
    v={k:s[k] for k in ['grid','id','region','area']};v['res512']=s['matched']
    for tag in variants:
     r=after[tag][j];assert (r['id'],r['region'],r['area'])==(s['id'],int(s['region']),int(s['area']))
     v[tag]=r['matched']
    delta.append(v)
  savecsv(B/'paired_regions.csv',delta)
  for tag in variants:print(tag,Counter((int(v['res512']),v[tag]) for v in delta if v['grid']=='128'))
def screen():
 ids,maps=maps_for('screen')
 ref={k:read(P/(k+'_screen.csv')) for k in ['res256','res512']}
 assert all(ids==[r['id'] for r in v] for v in ref.values())
 details=[];summary=[]
 for j,uid in enumerate(ids):
  x=[p[j] for p in maps]
  pr=masks(*x,128)
  for tag,mask in {**pr,'res512':x[1]>=.9,'res256':x[2]>=.85}.items():
   area=regions(mask)[1][1:];largest=int(area.max(initial=0))
   if tag in ref:assert largest==int(ref[tag][j]['largest'])
   details.append(dict(method=tag,id=uid,label=ref['res512'][j]['source_label'],flag=int(largest>=8),largest=largest,pixels=int(mask.sum())))
 for tag in variants:
  for cl in ['Blast','Healthy']:
   g=[r for r in details if r['method']==tag and r['label']==cl];n=len(g);a=sum(r['flag'] for r in g)
   print(tag,cl,a,n,flush=True)
   summary.append(dict(method=tag,label=cl,n=n,flagged=a,frac=a/n))
 savecsv(B/'per_screen.csv',details);savecsv(B/'new_screen.csv',summary)
if __name__=='__main__':
 for group in sys.argv[1:]:
  if group=='screen':screen()
  else:bench(group)
