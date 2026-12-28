"""Independently verify split hashes and identities on both grids."""
from evaluate13 import *
from eval_fixed import metrics
def scope():
 d=ds();cache=root/'Training/cache'
 train=read(cache/'train.csv')
 dev=read(cache/'dev.csv')
 masks=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 screen=read(out/'09_Reviewed/Benchmark/res512_screen.csv')
 index={r['id']:r for r in read(out/'02_Sources/JournalData/images.csv')}
 h=read(previous/'Healthy/train.csv')
 v=read(previous/'Healthy/validation.csv')
 assert len(set(r['id'] for r in train))==len(train)==391
 assert {r['sha'] for r in train}=={r['sha'] for r in read(previous/'Training/B/training.csv')}|{r['sha256'] for r in h}
 assert {r['sha'] for r in dev}=={r['sha'] for r in d.rows if r['role']=='dev'}
 assert len(h)==132 and len(v)==23
 assert sha(previous/'Healthy/train.csv')=='74edf5455d8b28703dfc3171f6c64f376ae95a20218912d99d2caee5ed64a064'
 assert sha(previous/'Healthy/validation.csv')=='48c35a768093329e90122329543c0f3a7076d34bab6cf2f973fb96c1335f56e3'
 sets={name:{r['sha'] for r in collection} for name,collection in [('train',train),('dev',dev),('masks',masks)]}
 sets.update(screen={index[r['id']]['sha256'] for r in screen},external_healthy={r['sha256'] for r in v})
 counts={k:len(s) for k,s in sets.items()}
 assert counts==dict(train=391,dev=30,masks=48,screen=894,external_healthy=23)
 assert len(set.union(*sets.values()))==sum(counts.values())
 summary=dict(counts=counts,training_types=dict(Counter(r['kind'] for r in train)),cross_split_exact_hash_matches=0,training_manifest_sha=sha(cache/'train.csv'),dev_manifest_sha=sha(cache/'dev.csv'))
 writejson(here/'scope.json',summary)
 print(summary,flush=True)
 return summary
def verify(tag,mode):
 name=tag+'_'+mode;folder=here/tag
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
 savecsv(folder/(mode+'_verified_masks.csv'),summary)
 print('Independent scoring verified',name,len(summary),flush=True)
 return summary
if __name__=='__main__':scope();verify(*sys.argv[1:3] if len(sys.argv)>1 else ['A','filtered'])

