"""Independent checks on frozen evidence. No model or benchmark files changed."""
from pathlib import Path
import csv,hashlib,io,json,math,zipfile
from collections import Counter
import numpy as np
from PIL import Image
from scipy.ndimage import label,binary_erosion,binary_dilation
from scipy.optimize import linear_sum_assignment
here=Path(__file__).resolve().parent
root=here.parent
def read(p):
 with (root/p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
 with (here/name).open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def meta(p):return json.loads((root/p).read_text(encoding='utf-8-sig'))
def sha(p):
 with (root/p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def train():
 lock=meta('Training/locked.json')
 for which,path in [('sha256','Fusion/'),('inputs','Training/'),('evidence','Fusion/')]:
  for f,h in meta('Fusion/frozen.json')[which].items():assert sha(path+f)==h,f
 assert sha('Training/model.safetensors')==lock['hash']
 for name in ['benchmark','screen']:
  q=meta('Benchmark/'+name+'_done.json')
  assert q['weights']==lock['hash'] and q['inputs']==sha('Benchmark/inputs.csv')
  for f,h in q['locks'].items():assert sha(f)==h
 checks=meta('Benchmark/decision.json')
 assert checks['sha']==sha('selected.json') and checks['thresholds']==sha('Benchmark/protocol.md')
 roster=read('Training/logs/roster.csv')
 assert len(roster)==len({r['sha'] for r in roster})==len({r['id'] for r in roster})==507
 fit={r['id']:r for r in roster if r['role']=='fit'}
 dev=read('Training/logs/dev.csv')
 assert dev==[r for r in roster if r['role']=='dev']
 assert len(fit)==439 and len(dev)==68
 for k in ('id','sha','group','fold_group'):assert not {r[k] for r in fit.values()}&{r[k] for r in dev}
 prev={r['sha'] for r in read('../15_Boundaries/Training/logs/train.csv')}
 assert prev=={r['sha'] for r in roster if not int(r['original_dev'])}
 older={r['sha'] for r in read('../09_Reviewed/Training/res512/training.csv')}
 assert older=={r['sha'] for r in roster if int(r['seen_in_A_fit'])}
 hashes=[{r['sha'] for r in roster},{r['sha'] for r in pairs},{sha('../02_Sources/JournalData/'+r['path']) for r in read('../09_Reviewed/Benchmark/res512_screen.csv')},{sha('../'+r['photo']) for r in read('../12_Augmentation/Healthy/validation.csv')}]
 assert len(set.union(*hashes))==507+48+894+23
 print('Distinct source files OK')
 visits=read('Training/logs/exposures.csv')
 assert len(visits)==len({v['hash'] for v in visits})==len({v['seed'] for v in visits})==5268
 assert len({(r['id'],r['epoch']) for r in visits})==5268
 for v in visits:
  source=fit[v['id']]
  assert source['kind']==v['kind'] and 0<int(v['valid'])<=192**2
  assert (int(v['positive'])==0)==(v['kind']=='Healthy')
  assert int(v['seed'])==17051+10000*int(v['epoch'])+int(source['index'])
 for step in range(1,361):
  b=[v for v in visits if int(v['step'])==step]
  assert {r['kind'] for r in b}=={'Blast','Brownspot','approved','Healthy'}
  assert all((step-1)//30+1==int(r['epoch']) for r in b)
 teacher=meta('Training/logs/teacher.json')
 y=read('Training/logs/history.csv')
 assert len(y)==12
 tp=0
 for j,r in enumerate(dev):
  if r['kind']=='Blast':
   with np.load(root/'Training/cache'/('%03d.npz'%int(r['index']))) as f:gt=f['target']
   with np.load(root/'Training/cache'/('%03d.npz'%int(r['index']))) as f:p=f['teacher']>=.9
   rec,ids=score(gt,p)
   tp+=rec['matched']
 for i,v in enumerate(y,1):
  assert int(v['epoch'])==i and sha(f'Training/epochs/epoch_{i:02}.safetensors')==v['hash']
  assert {v['id'] for v in visits if int(v['epoch'])==i}==set(fit)
  num={k:float(x) for k,x in v.items() if k!='hash'}
  calc=num['iou']+.3*num['small']/59+.15*num['tiny']/11-.12*num['healthy']/36-.3*num['brown']-.1*num['lost_hits']/tp-.2*num['lost_alerts']/teacher['blast']
  assert abs(calc-num['score'])<1e-10
 assert max(y,key=lambda r:float(r['score']))['hash']==lock['hash'] and lock['epoch']==4
 print('Epoch checks OK. A dev hits',tp,'Selected',lock['epoch'])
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
 for prefix in ('Benchmark/','Benchmark/Epoch12/'):
  ids={(r['model'],int(r['grid']),r['id'],int(r['region'])):tuple(int(r[k]) for k in ['area','matched','small','tiny']) for r in read(prefix+'targets.csv')}
  for row in read(prefix+'metrics.csv'):
   k=row['model'];n=int(row['grid'])
   with np.load(root/f'{prefix}Masks/{k}_{n}.npz') as bank:
    assert list(bank['ids'])==[r['id'] for r in pairs]
    predicted=bank['pred']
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
def photos():
 ref=read('../16_Diagnosis/Audit/decoder_replay.csv')
 hist={r['id']:r for r in ref}
 rows=read('Benchmark/photos.csv')
 older=read('Benchmark/Epoch12/photos.csv')
 stats=[]
 for lab,n in [('Healthy',420),('Blast',474)]:
  keys={r['id'] for r in ref if r['label']==lab}
  assert len(keys)==n
  for records,group in [(rows,'selected'),(older,'epoch12')]:
   for m in sorted({r['model'] for r in records}):
    sample=[r for r in records if r['label']==lab and r['model']==m]
    assert len(sample)==n and {r['id'] for r in sample}==keys
    yes={r['id'] for r in sample if int(r['flag'])}
    out=dict(group=group,label=lab,model=m,total=len(yes))
    for ctl,key in [('A_filtered','a_native'),('combined','combined_native')]:
     before={s for s in keys if int(hist[s][key])}
     if ctl==m:assert before==yes
     out[ctl+'_lost']=len(before-yes);out[ctl+'_gained']=len(yes-before)
    stats.append(out)
 save('flags.csv',stats)
 for row in stats:
  if row['model'] in ('joint','M_filtered'):print(row)
if __name__=='__main__':
 train();photos();masks()

