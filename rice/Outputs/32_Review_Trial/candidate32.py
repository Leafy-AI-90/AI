"""Research-only photo veto with frozen Joint_veto mask. JSON decision, optional new mask PNG."""
import argparse, importlib.util, os
from context_gate import *
import joblib
from functools import lru_cache
W=O/'33_Pair_Trial/Spatial'
def export():
 # Reconstruct all three calibration fits, check against 608 stored positive-photo scores.
 z=np.load(H/'aux.npz'); ids,X=np.load(H/'features.npz')['ids'],np.load(H/'features.npz')['features']
 rr=read(H/'followup_photos.csv')
 rows={r['id']:r for r in rr}
 sel=np.array([rows[k]['verified_fit']=='1' for k in ids])
 x=np.vstack([z['features'],X[sel]])
 target=np.r_[np.ones(len(z['ids']),int),[int(rows[u]['status']!='negative') for u in ids[sel]]]
 assert len(x)==237 and sum(target)==201
 cfg=json.loads((H/'followup.json').read_text())
 assert set(cfg['fit_ids'])==set(z['ids'])|set(ids[sel])
 models=[]
 for seed in cfg['seeds']:
  models.extend([ExtraTreesClassifier(n_estimators=240,min_samples_leaf=2,max_features='sqrt',class_weight='balanced',random_state=seed,n_jobs=1).fit(x,target),make_pipeline(StandardScaler(),LogisticRegression(C=.03,class_weight='balanced',max_iter=500)).fit(x,target)])
 p=H/'photo_models.joblib'
 joblib.dump(models,p,compress=3)
 models=joblib.load(p)
 with np.load(H/'external.npz') as t:
  a=np.vstack([X,t['features']]);keys=np.r_[ids,t['ids']]
 out=np.max([m.predict_proba(a)[:,1] for m in models],axis=0)
 assert len(out)==608 and np.allclose(out,[float(rows[u]['follow_score']) for u in keys],rtol=0,atol=1e-10)
 spatial=json.loads((W/'locked.json').read_text())
 assert sha(W/'forest.joblib')==spatial['inputs']['33_Pair_Trial/Spatial/forest.joblib']
 lock=dict(status='experimental',photo=cfg['threshold'],pixel=spatial['region_cutoff'],sklearn=sklearn.__version__,files={q.relative_to(O).as_posix():sha(q) for q in [p,H/'context_gate.py',H/'prepare.py',H/'candidate32.py',W/'forest.joblib',W/'native.py',W.parent/'pair_data.py']})
 (H/'candidate_lock.json').write_text(json.dumps(lock,indent=2))
 print('Verified',len(out),'saved confidence scores')
@lru_cache(maxsize=1)
def setup():
 cfg=json.loads((H/'candidate_lock.json').read_text())
 assert all(sha(O/q)==v for q,v in cfg['files'].items())
 sys.path.insert(0,str(O/'17_Multiscale/Blind/Benchmark'))
 import live_extra as live
 spec=importlib.util.spec_from_file_location('native_pixel_classifier',W/'native.py')
 n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n)
 forest=joblib.load(W/'forest.joblib');forest.n_jobs=1
 return cfg,live,n,joblib.load(H/'photo_models.joblib'),forest
def decide(im,mask=False):
 cfg,live,n,models,forest=setup()
 _,veto=live.fixed()
 with live.old.torch.inference_mode():
  a,c,b=live.old.evidence(im)
  flag=bool(live.fusion.screen_flags(im,a,c,b)['joint'] and not veto.veto(im,a,c,None,None))
  p=q=None
  if flag:
   lm=proposals(live.fusion.candidate.filtered(a,c,im,128)[0])
   assert lm.any()
   x=features(compact(im),lm,a,c)[None,:]
   p=max(float(m.predict_proba(x)[0,1]) for m in models)
   if p<cfg['photo']:
    rgb=np.asarray(im)
    ref=n.upscale(lm,rgb.shape[:2])
    q=float(n.support(forest,[n.samples(rgb,n.choose(np.flatnonzero(ref==i))) for i in range(1,int(lm.max())+1)]).max())
  after=bool(flag and (q is None or q>=cfg['pixel']))
  out=None
  if mask:
   out=np.zeros((512,512),bool)
   if after:
    out,info=live.live(im,(512,))[512]
    assert info['alert']
  return dict(joint_veto=flag,alert=after,suppressed=flag and not after,photo_score=p,pixel_score=q,research=True),out
def smoke():
 paths={r['id']:O/'02_Sources/JournalData'/r['path'] for r in read(O/'09_Reviewed/Benchmark/res512_screen.csv')}
 book={r['id']:r for r in read(H/'followup_photos.csv')}
 pix={r['id']:r for r in read(W/'photos.csv')}
 checks=[]
 for u in ['Healthy0313','Rifat0166','Rifat0198','Healthy0122','Healthy0008']:
  r=book[u]
  a,m=decide(decode(paths[u]),mask=u in ['Healthy0313','Rifat0166'])
  assert a['joint_veto']==bool(int(r['base']))
  assert int(a['alert'])==max(int(r['verified']),int(pix[u]['prediction'])),(u,r,a)
  checks.append(dict(id=u,**a,mask_pixels=int(m.sum()) if m is not None else ''))
  print(checks[-1],flush=True)
 save('smoke.csv',checks)
if __name__=='__main__':
 if sys.argv[1:]==['--export']:export()
 elif sys.argv[1:]==['--smoke']:smoke()
 else:
  parser=argparse.ArgumentParser(description=__doc__)
  parser.add_argument('photo',type=Path);parser.add_argument('--mask',type=Path)
  a=parser.parse_args()
  if a.mask and (a.mask.exists() or a.mask.suffix.lower()!='.png'):parser.error('Supply an unused PNG filename')
  info,m=decide(decode(a.photo),bool(a.mask))
  if a.mask:
   with a.mask.open('xb') as f:Image.fromarray(m.astype(np.uint8)*255).save(f,format='PNG')
  print(json.dumps(info))
