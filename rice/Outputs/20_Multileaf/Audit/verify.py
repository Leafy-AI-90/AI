"""Independent checks of held, historical, new, repeated exposure and mask evidence."""
from guards import *
from scipy.ndimage import binary_erosion,binary_dilation
from scipy.optimize import linear_sum_assignment
def train():
 lock=meta(t/'locked.json')
 assert sha(t/'verifier.py')==lock['code'] and sha(t/'fit20.py')==lock['fit_code'] and sha(d/'manifest.csv')==lock['data']
 old=read(t/'legacy.csv');new=read(t/'new.csv')
 original=read(o/'17_Multiscale/Training/logs/roster.csv')
 for u,r in zip(old,original,strict=True):assert all(u[k]==r[k] for k in ('id','kind','sha','role'))
 assert len(old)==507 and len(new)==15
 assert not {u['fold_group'] for u in original if u['role']=='dev'}&{u['fold_group'] for u in original if u['role']=='fit'}
 newids={u['id'] for u in new}
 fit={u['id'] for u in old if u['role']=='fit'}
 rows={u['id']:u for u in old+new}
 assert len(rows)==522 and len(fit)==439 and len({u['sha'] for u in old+new})==522
 allids=[]
 for u in old+new:allids.extend([u['id']]*int(u['n']))
 logfile=[]
 for k in arms:
  logged=read(t/k/'history.csv');assert len(logged)==16
  for i,u in enumerate(logged,1):
   assert int(u['epoch'])==i and sha(t/k/f'epochs/{i:02d}.safetensors')==u['sha256']
   assert abs(float(u['loss'])-(.5*float(u['Blast'])+.35*float(u['Healthy'])+.15*float(u['Brownspot'])))<1e-10
  assert min(logged,key=lambda u:float(u['loss']))==logged[-1]
  assert sha(t/k/'model.safetensors')==logged[-1]['sha256']==lock[k]['sha256']
  records=read(t/k/'exposure.csv')
  assert len(records)==7264 and len({int(u['step']) for u in records})==240
  for v in records:
   r=rows[v['id']]
   assert r['role']!='dev' and int(v['target'])==int(r['kind'] in ('approved','Blast')) and r['kind']==v['kind']
   assert allids[int(v['index1'])]==allids[int(v['index2'])]==r['id']
  for i in range(1,17):
   part=[v for v in records if int(v['epoch'])==i]
   assert {int(v['slot']) for v in part}==set(range(454))
   assert Counter(v['id'] for v in part if v['added']=='0')==Counter(fit)
   extras=[v for v in part if v['added']=='1'];assert len(extras)==15 and all(v['kind']=='Healthy' for v in extras)
   assert len(set(v['id'] for v in extras))==15
   if k=='multi':assert {v['id'] for v in extras}==newids
   else:assert {v['id'] for v in extras}<=fit
  logfile.append(records)
 for x,y in zip(*logfile,strict=True):
  if x['added']=='0':assert x==y
  else:assert all(x[k]==y[k] for k in x if k not in ('id','index1','index2'))
 print('training verified',len({u['id'] for u in logfile[0] if u['added']=='1'}),'repeat IDs')
 add=np.load(t/'new.npy')
 assert len(add)==45 and len({int(v[k]) for v in logfile[1] if v['added']=='1' for k in ('index1','index2')})==45
 ledger=read(d/'manifest.csv')
 train={u['id']:u for u in ledger if u['split']=='train'}
 assert set(train)==newids
 for j,u in enumerate(new):
  q=train[u['id']]
  assert q['sha256']==u['sha']
  raw=np.asarray(image(d/q['path']).resize((512,512),Image.Resampling.BICUBIC))
  padded=np.pad(raw,((52,52),(52,52),(0,0)),mode='reflect')
  for i,(y,x) in enumerate(json.loads(u['points'])):assert np.array_equal(padded[y:y+104,x:x+104],add[3*j+i])
 print('45 training centers verified')
def data():
 manifest=read(d/'manifest.csv')
 prior=o/'18_Healthy_Review'
 s=o/'19_Single_Leaf'
 old=read(prior/'manifest.csv')
 assert len(old)==402
 blocked={r['sha256'] for r in read(prior/'Audit/protected.csv')+old+read(s/'Style_manifest.csv')}
 historical={r['member'] for r in read(s/'Exposure/matches.csv')}
 z=zipfile.ZipFile(s/'Zenodo21140529/IoT-RiceMobileNet-v1.0.0.zip')
 assert len(manifest)==len({r['id'] for r in manifest})==len({r['sha256'] for r in manifest})==len({r['rgb_sha256'] for r in manifest})==43
 def thumb(im):return np.asarray(im.convert('L').resize((40,40),Image.Resampling.LANCZOS),dtype='float32')
 for r in manifest:
  path=d/r['path'];assert r['member'] not in historical and path.read_bytes()==z.read(r['member']) and sha(path)==r['sha256'] and r['sha256'] not in blocked
  assert hashlib.sha256(image(path).tobytes()).hexdigest()==r['rgb_sha256']
  assert {q['split'] for q in manifest if q['group']==r['group']}=={r['split']}
 assert Counter(r['split'] for r in manifest)=={'train':15,'eval_blast':17,'eval_healthy':11}
 assert len({r['group'] for r in manifest})==25
 def norm(x):
  v=x.reshape(len(x),-1);v=v-v.mean(axis=1,keepdims=True)
  return v/np.linalg.norm(v,axis=1,keepdims=True).clip(1e-8)
 a=np.stack([thumb(image(d/r['path'])) for r in manifest])
 b=np.stack([thumb(image(prior/r['path'])) for r in old])
 refs=norm(np.concatenate([a,b]))
 score=np.maximum.reduce([norm(np.rot90(frame,j,axes=(1,2)))@refs.T for frame in (a,a[:,:,::-1]) for j in range(4)])
 np.fill_diagonal(score,-1)
 print('D4 within, vs rejected, train/held',score[:,:43].max(),score[:,43:].max(),score[:15,15:43].max())
 assert [r['split'] for r in manifest[:15]]==['train']*15 and score.max()<.9
 print('manifest checks passed')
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
   if k in ('control','multi','control16','multi16','joint_veto'):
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

if __name__=='__main__':train();masks();data()

