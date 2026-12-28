"""Independently verify split hashes and identities on both grids."""
from evaluate14 import *
from eval_fixed import metrics
def scope():
 d=ds();cache=out/'13_Hard_Negatives/Training/cache'
 train=read(root/'Training/logs/train.csv')
 dev=read(cache/'dev.csv')
 masks=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 screen=read(out/'09_Reviewed/Benchmark/res512_screen.csv')
 index={r['id']:r for r in read(out/'02_Sources/JournalData/images.csv')}
 h=read(previous/'Healthy/train.csv')
 more=read(root/'Healthy/train.csv')
 merged=read(root/'Training/logs/healthy.csv')
 assert len(more)==54 and len(merged)==len(more)+len(h)
 assert {r['sha256'] for r in merged}=={r['sha256'] for r in h+more}
 assert all(sha(out/r['photo'])==r['sha256'] for r in merged)
 assert sha(root/'Healthy/train.csv')=='f5dd25e50c8625f1371f9edcbf7568a3097d564f1e43e2fc34c9af1101d8b6f5'
 v=read(previous/'Healthy/validation.csv')
 assert len(set(r['id'] for r in train))==len(train)==445
 assert {r['sha'] for r in train}=={r['sha'] for r in read(previous/'Training/B/training.csv')}|{r['sha256'] for r in h+more}
 assert {r['sha'] for r in dev}=={r['sha'] for r in d.rows if r['role']=='dev'}
 assert len(h)==132 and len(v)==23
 assert sha(previous/'Healthy/train.csv')=='74edf5455d8b28703dfc3171f6c64f376ae95a20218912d99d2caee5ed64a064'
 assert sha(previous/'Healthy/validation.csv')=='48c35a768093329e90122329543c0f3a7076d34bab6cf2f973fb96c1335f56e3'
 sets={name:{r['sha'] for r in collection} for name,collection in [('train',train),('dev',dev),('masks',masks)]}
 add=read(root/'Healthy/train_extra.csv')
 assert len(add)==32 and sha(root/'Healthy/train_extra.csv')=='ddbf2076af9632d797b420f850a144e935b54eb5256916b22747f8bf48829c97'
 assert all(sha(out/r['photo'])==r['sha256'] for r in add)
 sets.update(additional_healthy={r['sha256'] for r in add})
 sets.update(screen={index[r['id']]['sha256'] for r in screen},external_healthy={r['sha256'] for r in v})
 counts={k:len(s) for k,s in sets.items()}
 assert counts==dict(train=445,additional_healthy=32,dev=30,masks=48,screen=894,external_healthy=23)
 assert len(set.union(*sets.values()))==sum(counts.values())
 summary=dict(counts=counts,training_types=dict(Counter(r['kind'] for r in train)),cross_split_exact_hash_matches=0,training_manifest_sha=sha(root/'Training/logs/train.csv'),dev_manifest_sha=sha(cache/'dev.csv'))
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

