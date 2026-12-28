"""Identity, cohort and independent scoring checks for the augmentation study."""
from common import *
from eval_fixed import metrics
def scope():
 d=ds()
 dig=lambda a,k='sha':set(r[k] for r in a)
 approved=read(out/'10_Round2/approved.csv')
 original=read(out/'09_Reviewed/Training/res512/training.csv')
 index={r['id']:r for r in read(out/'02_Sources/JournalData/images.csv')}
 scr=read(out/'09_Reviewed/Benchmark/res512_screen.csv')
 pools=dict(prior=dig(original),approved=dig(approved,'image_sha256'),dev=dig([r for r in d.rows if r['role']=='dev']),masks=dig([r for r in d.rows if r['role'] in ('primary','challenge','external')]),screen={index[r['id']]['sha256'] for r in scr})
 assert len(pools['prior']&pools['approved'])==76
 pools['approved']-=pools['prior']
 if (root/'Healthy/train.csv').is_file():
  h=read(root/'Healthy/train.csv')
  assert sha(root/'Healthy/train.csv')=='74edf5455d8b28703dfc3171f6c64f376ae95a20218912d99d2caee5ed64a064'
  assert all(sha(out/r['photo'])==r['sha256'] for r in h)
  pools['healthy']=dig(h,'sha256')
 print('Cohorts', {k:len(v) for k,v in pools.items()},flush=True)
 assert len(set.union(*pools.values()))==sum(map(len,pools.values()))
 assert all(n==len(pools[k]) for k,n in dict(prior=240,approved=19,dev=30,masks=48,screen=894).items())
 tested=[]
 for tag in arms:
  path=root/'Training'/tag
  if not (path/'locked.json').exists():continue
  weight,h=lock(tag)
  if tag!='A':
   cfg=jsonfile(path/'settings.json')
   assert cfg['initial_sha256']==lock('A')[1] and cfg['threshold']==.9
   training=read(path/'training.csv')
   assert dig(training)==pools['prior']|pools['approved'] and len(training)==259
   exposure=read(path/'exposures.csv')
   assert {r['id'] for r in exposure if r['kind']!='Healthy'}=={r['id'] for r in training}
   if tag=='E':
    extra=read(path/'healthy.csv')
    assert {r['id'] for r in exposure if r['kind']=='Healthy'}=={r['id'] for r in extra}
    assert dig(extra,'sha256')==pools['healthy']
  tested.append(tag)
 result=dict(pools={k:len(v) for k,v in pools.items()},repeated_file_hashes=0,verified_training_arms=tested)
 writejson(here/'scope.json',result)
 print('sha check passed',tested,flush=True);return result
def verify(tag,mode):
 name=tag+'_'+mode;folder=here/(name if mode=='de' else tag)
 d=ds();rows=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 records={(int(r['grid']),r['id']):r for r in read(folder/'photos.csv') if r['model']==name}
 pair={(int(r['grid']),r['id'],int(r['region'])):int(r['matched']) for r in read(folder/'regions.csv') if r['model']==name}
 summary=[]
 for n in [128,512]:
  z=np.load(folder/f'{mode}_{n}.npz')
  a=np.load(here/'A'/f'filtered_{n}.npz')
  ids=[r['id'] for r in rows]
  assert ids==list(z['ids'])==list(a['ids'])
  p=z['pred'];base=a['pred']
  for i,r in enumerate(rows):
   k=r['id'];target=np.asarray(d.pair(r)[1].resize((n,n),Image.Resampling.NEAREST))>127
   rec=records[n,k]
   measured,observations=metrics(target,p[i],n)
   for metric in ('tp','fp','fn','regions','matched','proposed'):
    assert int(rec[metric])==measured[metric]
   if r['label']=='Blast':
    for hit in observations:assert pair[n,k,hit['region']]==hit['matched']
   summary.append(dict(grid=n,id=k,label=r['label'],changed_pixels=int((p[i]!=base[i]).sum()),removed_marked_pixels=int((target&base[i]&~p[i]).sum()),added_marked_pixels=int((target&~base[i]&p[i]).sum()),iou=measured['IoU']))
 savecsv(here/'verified_masks.csv',summary)
 print('Independent scoring verified',name,len(summary),flush=True)
 return summary
if __name__=='__main__':scope();verify(*sys.argv[1:3] if len(sys.argv)>1 else ['A','filtered'])

