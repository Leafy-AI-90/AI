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
sys.path[:0]=[str(root/'Leaf'),str(root/'Tiny')]
import leaf,tiny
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
 for prefix in ('Benchmark/',):
  ids={(r['model'],int(r['grid']),r['id'],int(r['region'])):tuple(int(r[k]) for k in ['area','matched','small','tiny']) for r in read(prefix+'targets.csv')}
  for row in read(prefix+'metrics.csv'):
   k=row['model'];n=int(row['grid'])
   with np.load(root/f'{prefix}Masks/{k}_{n}.npz') as bank:
    assert list(bank['ids'])==[r['id'] for r in pairs]
    predicted=bank['pred']
   if k in ('Leaf','joint_veto'):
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
 save('rescored.csv',checks)
 print('Scored',len(checks),'series')


def verify():
 old={(r['group'],r['id']):r for r in read(cohort/'photos.csv')}
 screen={r['id']:r for r in read(o/'17_Multiscale/Blind/Benchmark/screen_photos.csv')}
 archive={r['id']:r for r in read(cohort.parent/'Data/manifest.csv') if r['split']!='train'}
 paths={r['id']:o/'02_Sources/JournalData'/r['path'] for r in read('../09_Reviewed/Benchmark/res512_screen.csv')}
 new=read(b/'photos.csv')+read(b/'archive_photos.csv')
 assert len(old)==len(new)==970 and set(old)=={(r['group'],r['id']) for r in new}
 plan=meta(b/'decision.json')
 assert plan['protocol']==sha(b/'protocol.md') and sha(b/'score21.py')==plan['code']
 for k,h in plan['results'].items():assert sha(b/k)==h
 for f in ['leaf','tiny']:
  doc=meta(b/f'{f}_lock.json')
  assert sha(root/f.title()/f'{f}.py')==doc['digest'] and sha(b/f'{f}_votes.csv')==doc['votes']
 assert (root/'Leaf/leaf.sha256').read_text().split()[0]==sha(root/'Leaf/leaf.py')
 for f,h in meta(root/'Tiny/lock.json')['sha256'].items():assert sha(root/'Tiny'/f)==h
 tv={r['id']:r for r in read(b/'tiny_votes.csv')}
 with zipfile.ZipFile(Path.home()/'Downloads/Rice_handoff.zip') as z:
  bm={r['id']:z.read('Rice_handoff/'+r['photo']) for r in pairs}
 status=[]
 for g in ('benchmark','archive','screen'):
  rows=[r for r in new if r['group']==g]
  if g!='archive':
   src=o/('17_Multiscale' if g=='screen' else '15_Boundaries')/'Maps'
   for arm in (['A'] if g=='screen' else ['A','context']):
    doc=meta(src/f'{arm}_{g}.json')
    assert doc['ids']==[r['id'] for r in rows] and doc['map_sha']==sha(src/f'{arm}_{g}.npy')
   aa=np.load(src/f'A_{g}.npy',mmap_mode='r')
  if g=='benchmark':
   cc=np.load(src/'context_benchmark.npy',mmap_mode='r')
   masks={}
   for k in ['joint_veto','Tiny','Both','Leaf']:
    for n in (128,512):
     with np.load(b/f'Masks/{k}_{n}.npz') as bank:
      assert list(bank['ids'])==[r['id'] for r in rows]
      masks[k,n]=bank['pred']
  def replay(i):
   r=rows[i];uid=r['id'];prior=old[g,uid]
   assert prior['label']==r['label'] and prior['joint_veto']==r['flag']==r['joint_veto']==r['Tiny']
   active=int(r['flag'])
   if g=='screen':
    assert r['flag']==screen[uid]['current']
    if active:im=image(paths[uid]);a=aa[i]
   elif g=='archive':
    q=archive[uid]
    path=cohort.parent/'Data'/q['path'];assert sha(path)==q['sha256']
    im=image(path)
    with np.load(cohort/f'Cache/{uid}.npz') as v:a=v['a']
   else:
    im=image(io.BytesIO(bm[uid]));a=aa[i];c=cc[i]
   vote=leaf.assess(im,a) if active else {'eligible':False,'veto':False,'reason':'inactive'}
   assert int(vote['eligible'])==int(r['eligible']) and int(vote['veto'])==int(r['veto']) and vote['reason']==r['reason'],r
   assert r['Both']==r['Leaf']==str(int(active and not vote['veto']))
   if g=='benchmark':
    low,high=(masks['joint_veto',n][i] for n in [128,512])
    assert tiny.active(low)==bool(active)
    upd=tiny.refine(im,a,c,None,None,low,high)
    assert int(upd['eligible'])==int(tv[uid]['eligible'])
    for n,before in [(128,low),(512,high)]:
     after=upd[f'mask{n}']
     assert np.array_equal(after,masks['Tiny',n][i])
     assert np.array_equal(after&~np.bool_(vote['veto']),masks['Both',n][i])
     assert np.array_equal(before&~np.bool_(vote['veto']),masks['Leaf',n][i])
     assert not (before&~after).any() and int((after&~before).sum())==int(tv[uid][f'added{n}'])
     assert not (binary_dilation(before,np.ones((3,3),bool))&(after&~before)).any()
   return dict(group=g,id=uid,label=r['label'],prior=active,gate=vote['reason'],eligible=int(vote['eligible']),veto=int(vote['veto']),after=int(r['Both']))
  with ThreadPoolExecutor(3) as ex:result=list(ex.map(replay,range(len(rows))))
  status.extend(result)
  print(g,Counter((r['label'],r['gate']) for r in result),flush=True)
 save('replay.csv',status)
if __name__=='__main__':masks();verify()

