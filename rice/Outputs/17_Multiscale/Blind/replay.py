"""Independent extra-veto decision and lesion identity replay. Only writes replay.csv here."""
from pathlib import Path
import sys,csv,json,hashlib,io,zipfile,importlib.util
from collections import Counter
import numpy as np
from PIL import Image,ImageOps
from scipy.ndimage import label
here=Path(__file__).resolve().parent
root=here.parent
sys.path[:]=[str(root/'Audit'),str(root/'Training'),str(root/'Fusion')]+[p for p in sys.path if Path(p).resolve()!=here]
from verify import score,sha,meta,read,pairs
from run_image import old,ms
import fusion
old.torch.set_num_threads(2)
def verify_locks():
 for path,files in [('',meta('Blind/Benchmark/checked.json')['files']),('Blind/',meta('Blind/Benchmark/lock.json')),('',meta('Blind/veto_manifest.json')['sha256']),('Fusion/',meta('Fusion/frozen.json')['sha256'])]:
  for f,digest in files.items():assert sha(path+f)==digest,f
 for group in ['benchmark','screen']:
  for key in ['A','context']:
   base=('../15_Boundaries/Maps/' if group=='benchmark' else 'Maps/')+key+'_'+group
   assert sha(base+'.npy')==meta(base+'.json')['map_sha']
def independent(im,p,c):
 assert p.shape==(512,512) and c.shape==(256,256) and np.isfinite(p).all() and np.isfinite(c).all()
 core=p>=.90;wide=p>=.50
 n=int(core.sum());fields=dict(core=n)
 if not 1<=n<=1024:return '',fields
 cc=np.repeat(np.repeat(c,2,axis=0),2,axis=1)
 rgb=np.array(im.resize((512,512),Image.Resampling.BICUBIC),dtype=np.float32)
 delta=np.pad(rgb[:,:,0]-rgb[:,:,1],1,mode='symmetric')
 # Replicate the two spatial means of a 3x3 filter in float32.
 u=(delta[:-2,:]+delta[1:-1,:]+delta[2:,:])/3
 temp=(u[:,:-2]+u[:,1:-1]+u[:,2:])/3
 peak=temp[wide].max();median=np.quantile(temp[core],.5);upper=np.quantile(temp[core],.95)
 mx=cc[wide].max();avg=cc[core].mean()
 fields.update(c_max=float(mx),c_mean=float(avg),median=float(median),peak=float(peak),p95=float(upper))
 if mx<.5 and avg<.20 and median<=0 and peak<32:return 'unsupported',fields
 if peak<4 and median< -4 and upper<=0:return 'green',fields
 return '',fields
def rgb(p):
 with Image.open(p) as source:return ImageOps.exif_transpose(source).convert('RGB')
def active(p):
 ids,_=label(p,np.ones((3,3)))
 return int(np.bincount(ids.ravel())[1:].max(initial=0)>=8)
@old.torch.inference_mode()
def run():
 verify_locks()
 spec=importlib.util.spec_from_file_location('extra_locked',here/'veto.py')
 locked=importlib.util.module_from_spec(spec);spec.loader.exec_module(locked)
 original={r['id']:r for r in read('../16_Diagnosis/Audit/decoder_replay.csv')}
 results=[];tested=[];actual=Counter();support=Counter()
 for group in ('screen','benchmark','external'):
  if group=='screen':
   rows=read('../09_Reviewed/Benchmark/res512_screen.csv')
   initial={r['id']:int(r['flag']) for r in read('Benchmark/photos.csv') if r['model']=='joint'}
   assert initial=={k:int(r['combined_native']) for k,r in original.items()} and len(initial)==894
   photos=read('Blind/Benchmark/screen_photos.csv')
   def image(r):return rgb(root/'../02_Sources/JournalData'/r['path'])
  elif group=='benchmark':
   rows=pairs
   with np.load(root/'Benchmark/Masks/joint_128.npz') as f:initial={k:active(v) for k,v in zip(f['ids'],f['pred'],strict=True)}
   photos=read('Blind/Benchmark/benchmark_photos.csv')
   archive=zipfile.ZipFile(Path.home()/'Downloads/Rice_handoff.zip')
   def image(r):return rgb(io.BytesIO(archive.read('Rice_handoff/'+r['photo'])))
  else:
   rows=read('../12_Augmentation/Healthy/validation.csv')
   initial={r['id']:int(r['flag']) for r in read('Benchmark/external_photos.csv') if r['model']=='joint'}
   photos=read('Blind/Benchmark/external.csv')
   def image(r):return rgb(root.parent/r['photo'])
  if group!='external':
   base='../15_Boundaries/Maps/' if group=='benchmark' else 'Maps/'
   a,c=[np.load(root/(base+tag+'_'+group+'.npy'),mmap_mode='r') for tag in ('A','context')]
   for tag in ('A','context'):assert [r['id'] for r in rows]==meta(base+tag+'_'+group+'.json')['ids']
  for i,(r,out) in enumerate(zip(rows,photos,strict=True)):
   k=r['id'];prior=initial[k];assert k==out['id'] and prior==int(out['joint'])
   if group=='screen':assert out['label']==r['source_label']==original[k]['label']
   reason=''
   if prior:
    im=image(r)
    if group=='external':p,q,b=old.evidence(im)
    else:p,q=a[i],c[i]
    reason,values=independent(im,p,q)
    assert reason==locked.reason(im,p,q)
    assert bool(reason)==locked.veto(im,p,q,None,None)
    if group=='screen':
     support[(out['label'],'all')]+=1
     if 'peak' in values:support[(out['label'],'small')]+=1
    if reason:
     assert group=='screen'
     aa,cc,bb=old.evidence(im)
     assert locked.reason(im,aa,cc)==reason
     m=ms.predict(im,aa,cc,ms.load())
     z=fusion.tiled(im) if fusion.high_detail(im) else None
     both=[fusion.variants(im,aa,cc,bb,m,n,zoom=z)['joint'] for n in (128,512)]
     assert active(both[0]) and fusion.screen_flags(im,aa,cc)['joint']
     results.append(dict(id=k,label=out['label'],reason=reason,joint128_pixels=int(both[0].sum()),joint512_pixels=int(both[1].sum()),**values))
   after=prior-int(bool(reason))
   assert int(out['current'])==after and int(out['veto'])==int(bool(reason)) and out.get('reason','')==reason,k
   actual[group,out.get('label','external')]+=after
  print(group,actual,support,flush=True)
 assert len(results)==3 and all(r['label']=='Healthy' for r in results)
 print(results,flush=True)
 targets={(r['id'],int(r['grid']),int(r['region'])):(int(r['area']),int(r['matched']),int(r['small']),int(r['tiny'])) for r in read('Blind/Benchmark/targets.csv') if r['model']=='extra_veto'}
 for n in (128,512):
  total=Counter()
  with np.load(root/f'Benchmark/Masks/joint_{n}.npz') as prev,np.load(here/f'Benchmark/Masks/extra_veto_{n}.npz') as curr:
   assert np.array_equal(prev['ids'],curr['ids']) and np.array_equal(prev['pred'],curr['pred'])
   for k,mask,r in zip(curr['ids'],curr['pred'],pairs,strict=True):
    assert k==r['id']
    if r['label']!='Blast':continue
    y=Image.open(io.BytesIO(archive.read('Rice_handoff/'+r['mask']))).convert('L')
    gt=np.asarray(y.resize((n,n),Image.Resampling.NEAREST))>127
    stats,ids=score(gt,mask);total.update(stats)
    for j,key in enumerate(ids,1):assert targets.pop((k,n,j))==key
   assert total['small']==(39 if n==128 else 33)
   print(n,total)
 assert not targets
 verify_locks()
 with (here/'replay.csv').open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
if __name__=='__main__':run()
