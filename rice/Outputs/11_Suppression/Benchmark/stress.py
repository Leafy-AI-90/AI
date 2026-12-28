from recheck import *
from PIL import Image
import io,importlib
def check():
 import chroma,debris
 modules=['chroma']+[f.name.split('_vetoes')[0] for f in sorted((root/'Engine').glob('*_vetoes.csv'))]
 modules=[importlib.import_module(k) for k in modules]
 use_view=any(k.__name__=='mirror' for k in modules)
 flip=np.load(here/'Flip/flip_screen.npy',mmap_mode='r') if use_view else None
 tags,flag=extras()
 ids,o,c=maps('screen')
 data=read(out/'09_Reviewed/Benchmark/res512_screen.csv')
 assert [r['id'] for r in data]==ids
 code={r['id']:int(r['without_new']) for r in read(B/'guard_control.csv') if r['group']=='screen'}
 assert len(code)==894
 index={r['id']:r for r in read(out/'02_Sources/JournalData/images.csv')}
 rows=[];validation=[]
 for j,r in enumerate(data):
  k=r['id'];f=out/'02_Sources/JournalData'/r['path']
  b=f.read_bytes();s=hashlib.sha256(b).hexdigest()
  assert s==index[k]['sha256'] and r['path']==index[k]['path']
  validation.append(dict(id=k,sha=s))
  if not code[k]:continue
  with Image.open(io.BytesIO(b)) as src:
   src.draft('RGB',(480,480));im=src.convert('RGB')
  buf=io.BytesIO();im.save(buf,format='JPEG',quality=85,subsampling=2)
  jpeg=Image.open(io.BytesIO(buf.getvalue())).convert('RGB')
  scaled=im.resize((round(im.width*.75),round(im.height*.75)),Image.Resampling.BICUBIC)
  guard=policy.masks(o[j],o[j],c[j],128,['guard'])['guard']
  for case,img in [('original',im),('q85',jpeg),('scale75',scaled)]:
   v={}
   for mod in modules:
    args=(o[j],c[j],img)
    v.update(mod.vetoes(*args,flip[j]) if mod.__name__=='mirror' else mod.vetoes(*args))
   assert set(v)==set(tags)
   if case=='original':assert v==flag['screen',k],k
   newmask=guard&~debris.reject(img,guard)
   v['debris']=policy.regions(newmask)[1][1:].max(initial=0)<8
   for name in ('bright_union','light_only'):v[name+'_debris']=v[name] or v['debris']
   rows.append(dict(id=k,label=r['source_label'],case=case,**{t:int(v[t]) for t in v}))
  if j%180==0:print(j,flush=True)
 tags+=['debris','bright_union_debris','light_only_debris']
 assert len(rows)==3*575
 savecsv(here/'robustness_vetoes.csv',rows)
 base={(r['id']):r for r in rows if r['case']=='original'}
 summary=[]
 for case in ['original','q85','scale75']:
  for t in tags:
   values={}
   for cl,n in [('Blast',452),('Healthy',123)]:
    a=[r for r in rows if r['label']==cl and r['case']==case];assert len(a)==n
    lost=sum(r[t] for r in a);values[cl+'_flags']=n-lost;values[cl+'_lost']=lost
    values[cl+'_new_loss']=sum(r[t] and not base[r['id']][t] for r in a)
    values[cl+'_retained_veto']=sum(r[t] and base[r['id']][t] for r in a)
   summary.append(dict(method=t,case=case,**values))
 savecsv(here/'robustness.csv',summary)
 d=ds();evrows=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 assert [r['id'] for r in evrows]==maps('benchmark')[0]
 dev=[r for r in d.rows if r['role']=='dev']
 assert [r['id'] for r in dev]==maps('dev')[0]
 hashes=lambda rows:set(r['sha'] for r in rows)
 fit=read(out/'09_Reviewed/Training/res512/training.csv')
 assert fit==read(out/'09_Reviewed/Training/res256/training.csv') or hashes(fit)==hashes(read(out/'09_Reviewed/Training/res256/training.csv'))
 sets=[hashes(a) for a in [fit,dev,evrows,validation]]
 assert [len(s) for s in sets]==[240,30,48,894] and len(set.union(*sets))==sum(map(len,sets))
 meta=json.loads((prior/'selected.json').read_text(encoding='utf-8-sig'))
 for path,h in zip(meta['dependencies'],meta['hashes']):assert sha(prior/path)==h
 check=dict(train=len(fit),dev=len(dev),mask_benchmark=len(evrows),image_screen=len(data),exact_hash_intersections=0,original_rgb_vetoes_reproduced_on_previously_flagged_photos=len(base),unchanged_by_veto_design=len(data)-len(base),verified_hashes=meta['hashes'])
 (here/'scope.json').write_text(json.dumps(check,indent=2))
 print(check)
if __name__=='__main__':check()
