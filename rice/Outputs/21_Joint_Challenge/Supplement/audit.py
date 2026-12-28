from pathlib import Path
import sys,csv,hashlib,json,io,zipfile,math
from collections import Counter
from PIL import Image,ImageOps
import numpy as np
from scipy.ndimage import label, uniform_filter
here=Path(__file__).resolve().parent
root=here.parent
t=root/'Training'
b=root/'Benchmark'
d=root/'Data'
o=root.parent
def read(p):
 with (root/p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
 with (here/name).open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def meta(p):return json.loads((root/p).read_text(encoding='utf-8-sig'))
def sha(p):
 with (root/p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def image(p):
 with Image.open(p) as im:return ImageOps.exif_transpose(im).convert('RGB')
from scipy.ndimage import binary_erosion,binary_dilation
from scipy.optimize import linear_sum_assignment
from concurrent.futures import ThreadPoolExecutor

cohort=o/'20_Multileaf/Benchmark'
def score(y,p):
 N=np.ones((3,3),bool)
 n=len(y);r=n//128
 gt,k=label(y,N);pred,m=label(p,N)
 areas=np.bincount(gt.ravel())[1:]
 sizes=np.bincount(pred.ravel())[1:]
 common=np.zeros((k,m),int)
 both=y&p;np.add.at(common,(gt[both]-1,pred[both]-1),1)
 iou=common/(areas[:,None]+sizes-common)
 x,z=linear_sum_assignment(-iou)
 hit=iou[x,z]>=.50
 matched=set(x[hit]);wrong=np.delete(sizes,z[hit])
 small=areas<32*r*r;tiny=areas<=4*r*r
 inner=lambda a:a&~binary_erosion(a,N)
 gy,gp=inner(y),inner(p)
 axis=np.arange(-r,r+1)**2
 disk=axis[:,None]+axis<=r*r
 near=lambda a,b:int((a&binary_dilation(b,disk)).sum())
 summary=dict(tp=both.sum(),fp=(p&~y).sum(),fn=(y&~p).sum(),matched=len(matched),small=small[x[hit]].sum(),tiny=tiny[x[hit]].sum(),
  splits=((common>0).sum(axis=1)>1).sum(),merges=((common>0).sum(axis=0)>1).sum(),unmatched=len(wrong),one=(wrong==1).sum(),
  ref_edge=gy.sum(),pred_edge=gp.sum(),pred_near=near(gp,gy),ref_near=near(gy,gp),exact_edge=(gp&gy).sum())
 ids=[(int(v),int(j in matched),int(small[j]),int(tiny[j])) for j,v in enumerate(areas)]
 return summary,ids
pairs=[r for r in read('../../RicePilot/Training/split.csv') if r['role'] in ('primary','challenge','external')]
def masks():
 data=[]
 with zipfile.ZipFile(Path.home()/'Downloads/Rice_handoff.zip') as z:
  for q in pairs:
   assert hashlib.sha256(z.read('Rice_handoff/'+q['photo'])).hexdigest()==q['sha']
   data.append(Image.open(io.BytesIO(z.read('Rice_handoff/'+q['mask']))).convert('L'))
 checks=[]
 for prefix in ('Supplement/',):
  ids={(r['model'],int(r['grid']),r['id'],int(r['region'])):tuple(int(r[k]) for k in ['area','matched','small','tiny']) for r in read(prefix+'targets.csv')}
  for row in read(prefix+'metrics.csv'):
   k=row['model'];n=int(row['grid'])
   with np.load(root/f'{prefix}Masks/{k}_{n}.npz') as bank:
    assert list(bank['ids'])==[r['id'] for r in pairs]
    predicted=bank['pred']
   if k in ('joint_veto',):
    with np.load(o/f'17_Multiscale/Blind/Benchmark/Masks/extra_veto_{n}.npz') as bank:assert np.array_equal(predicted,bank['pred'])
   totals=Counter();brown=Counter()
   for q,y,p in zip(pairs,data,predicted,strict=True):
    gt=np.asarray(y.resize((n,n),Image.Resampling.NEAREST))>127
    if q['label']=='Brownspot':
     brown.update(dict(covered=(gt&p).sum(),pixels=gt.sum()));continue
    stats,truth=score(gt,p)
    for j,item in enumerate(truth,1):assert ids.pop((k,n,q['id'],j))==item
    totals.update(stats)
   for key,value in totals.items():assert int(row[key])==value,(k,n,key,value,row[key])
   edge_p=totals['pred_near']/totals['pred_edge'];edge_r=totals['ref_near']/totals['ref_edge']
   assert math.isclose(float(row['edge_f1']),2*edge_p*edge_r/(edge_p+edge_r))
   assert math.isclose(float(row['pooled_iou']),totals['tp']/(totals['tp']+totals['fp']+totals['fn']))
   assert math.isclose(float(row['brown']),brown['covered']/brown['pixels'])
   checks.append(dict(series=prefix,model=k,n=n,**totals))
  assert not ids
 save('audit_rescored.csv',checks)
 print('Scored',len(checks),'series')



def persistence():
 active=read(here/'persistence_votes.csv')
 assert len(active)==942
 previous=read(b/'controls.csv')
 for r,u in zip(active,previous,strict=True):assert all(r[k]==q for k,q in u.items())
 lock=meta(here/'persistence_lock.json')
 assert sha(root/'Persistence/persistence.py')==lock['digest']==(root/'Persistence/persistence.sha256').read_text().split()[0]
 assert sha(here/'persistence_votes.csv')==lock['votes'] and sha(here/'protocol.md')==lock['protocol']
 source=read(root/'Persistence/development.csv')
 assert {r['index'] for r in source}=={r['index'] for r in read(root/'Leaf/audit.csv')}
 assert len(source)==191
 roster=read(o/'17_Multiscale/Training/logs/roster.csv')
 for q in source:
  r=roster[int(q['index'])]
  assert (r['role'],r['kind'])==(q['role'],q['kind']) and q['role'] in ('fit','dev')
 if (here/'archive_photos.csv').is_file():active+=read(here/'archive_photos.csv')
 prior={(q['group'],q['id']):q for q in read(cohort/'photos.csv')}
 for q in active:
  r=prior[q['group'],q['id']]
  assert q['label']==r['label'] and q['flag']==r['joint_veto']==q['eligible']
  if int(q['eligible']):
   v,e,m=[float(q[k]) for k in ['score','repeat_fraction','both_fraction']]
   assert 0<=m<=e<=1 and 0<=v<=1
   assert (np.float32(v)<np.float32(.90))==(e==0)==bool(int(q['veto']))
  else:assert q['reason']=='inactive' and int(q['veto'])==0
 stats=[]
 for g,lab in sorted({(r['group'],r['label']) for r in active}):
  x=[r for r in active if r['group']==g and r['label']==lab and int(r['eligible'])]
  s=dict(cohort=g,label=lab,n=len(x),lost=sum(int(q['veto']) for q in x),none_both=sum(float(q['both_fraction'])==0 for q in x))
  for k in ['score','repeat_fraction','both_fraction']:
   a=[float(q[k]) for q in x]
   s['min_'+k]=min(a);s['median_'+k]=np.median(a);s['max_'+k]=max(a)
  print(s)
  stats.append(s)
 save('audit_support.csv',stats)
 for k in ['score','repeat_fraction','both_fraction']:
  x,y=[np.array([float(q[k]) for q in active if q['label']==lab and q['group']=='screen' and int(q['eligible'])]) for lab in ['Blast','Healthy']]
  print(k,'blast-ranked-higher, half credit ties',float((x[:,None]>y).mean()+.5*(x[:,None]==y).mean()))
def finalize():
 for f,h in meta(root/'Tile/lock.json').items():assert sha(root/'Tile'/f)==h
 decision=meta(here/'decision.json')
 assert sha(here/'additional21.py')==decision['code'] and sha(here/'protocol.md')==decision['protocol']
 for f,h in decision['results'].items():assert sha(here/f)==h
 lock=meta(here/'tile_lock.json')
 assert sha(root/'Tile/tile_consensus.py')==lock['digest'] and sha(here/'tile_votes.csv')==lock['votes']
 assert [sha(here/f'Masks/Tile_{n}.npz') for n in (128,512)]==lock['masks']
 photos=read(here/'photos.csv')
 assert len(photos)==942
 for q,r in zip(photos,read(here/'persistence_votes.csv'),strict=True):assert all(q[k]==v for k,v in r.items())
 if (here/'archive_photos.csv').is_file():
  archive=read(here/'archive_photos.csv')
  assert len(archive)==28 and {r['id'] for r in archive}=={r['id'] for r in read(cohort/'held_controls.csv')}
  photos+=archive
 for q in photos:
  assert int(q['joint_veto'])==int(q['flag'])==int(q['Tile'])
  assert int(q['Both'])==int(q['Persistence'])==int(q['flag'])-int(q['veto'])
 tv=read(here/'tile_votes.csv')
 bm=[q for q in photos if q['group']=='benchmark']
 ref=o/'16_Diagnosis/Augmentation/Maps/zoom_benchmark.npy'
 doc=meta(ref.with_suffix('.json'))
 assert doc['map_sha']==sha(ref) and doc['ids']==[r['id'] for r in bm]
 z=np.load(ref,mmap_mode='r')
 additions=[]
 for n in (128,512):
  def masks(k):
   with np.load(here/f'Masks/{k}_{n}.npz') as f:
    assert list(f['ids'])==[r['id'] for r in bm]
    return f['pred']
  base=masks('joint_veto');tile=masks('Tile');both=masks('Both');per=masks('Persistence')
  for i,(r,w) in enumerate(zip(bm,tv,strict=True)):
   assert w['id']==r['id']
   assert int(w['eligible'])==int(bool(int(r['flag'])) and min(int(r['width']),int(r['height']))>=896)
   if int(w['eligible']):assert np.isfinite(z[i]).all() and z[i].max()>0
   if int(r['veto']):assert not both[i].any() and not per[i].any()
   else:assert np.array_equal(base[i],per[i]) and np.array_equal(tile[i],both[i])
   assert not (base[i]&~tile[i]).any()
   new=tile[i]&~base[i]
   assert not (binary_dilation(base[i],np.ones((3,3),bool))&new).any()
   assert new.sum()==int(w[f'added{n}'])
   _,k=label(new,np.ones((3,3),bool))
   assert k<=3
   if k:
    with zipfile.ZipFile(Path.home()/'Downloads/Rice_handoff.zip') as ar:
     mm=Image.open(io.BytesIO(ar.read('Rice_handoff/'+pairs[i]['mask']))).convert('L')
     gt,_=label(np.asarray(mm.resize((n,n),Image.Resampling.NEAREST))>127,np.ones((3,3),bool))
    plus,_=label(new,np.ones((3,3),bool))
    for ix in range(1,k+1):
     mask=plus==ix;overlap=np.bincount(gt[mask])[1:];u=overlap.argmax()+1 if overlap.any() else 0
     target=int((gt==u).sum()) if u else 0
     inter=int(overlap[u-1]) if u else 0
     additions.append(dict(grid=n,image=r['id'],pixels=int(mask.sum()),reference=u or '',ref_area=target,overlap=inter,iou=inter/(int(mask.sum())+target-inter)))
   if int(w['eligible']):
    info=json.loads(w['diagnostics'])
    assert k==len(info[f'added{n}'])
    for x in info[f'added{n}']:
     assert .60<=x['iou']<=1 and .65<=x['ratio']<=1 and x['shift']<=min(2.,.25*np.sqrt(min(x['area1'],x['area2'])))
     assert x['peak']>=.99 and x['contrast']>=15 and 8<=x['pixels']<=80
     assert (n==512 and x['pixels']==x['projected']) or (n==128 and 1<=x['projected']<=5)
   else:assert k==0
 if additions:save('audit_additions.csv',additions)
 print('checked paired flags, masks, gates and tile diagnostics')
if __name__=='__main__':
 if (here/'persistence_lock.json').exists():persistence()
 if (here/'decision.json').exists():finalize();masks()

