"""Diagnostic only. Replay existing proposal thresholds and compare with the missed labels."""
from verify import *
from scipy import ndimage as nd
idx={r['id']:int(r['eligible']) for r in read(b/'tiny_votes.csv')}
targets={(r['id'],int(r['region'])):r for r in read(b/'targets.csv') if r['model']=='Both' and r['grid']=='512' and r['tiny']=='1' and r['matched']=='0'}
aa=np.load(o/'15_Boundaries/Maps/A_benchmark.npy',mmap_mode='r')
with np.load(b/'Masks/joint_veto_512.npz') as f:base=f['pred']
result=[]
with zipfile.ZipFile(Path.home()/'Downloads/Rice_handoff.zip') as z:
 for i,r in enumerate(pairs):
  uid=r['id']
  if r['label']!='Blast':continue
  gt=image(io.BytesIO(z.read('Rice_handoff/'+r['mask']))).convert('L')
  truth=np.asarray(gt.resize((512,512),Image.Resampling.NEAREST))>127
  marks,n=nd.label(truth,tiny.N)
  a=aa[i];forbidden=nd.maximum_filter(base[i],7)
  peaks=(a>=.5)&(a==nd.maximum_filter(a,7))&~forbidden
  ids,k=nd.label(peaks,tiny.N)
  centers=sorted(nd.maximum_position(a,ids,np.arange(1,k+1)),key=lambda p:-a[p])[:64] if k else []
  rgb=np.asarray(image(io.BytesIO(z.read('Rice_handoff/'+r['photo']))).resize((512,512),Image.Resampling.BICUBIC),dtype=np.float32)
  windows=np.zeros_like(truth);contours=np.zeros_like(truth)
  for y,x in centers:
   if min(y,x,511-y,511-x)<12:continue
   patch=np.s_[y-12:y+13,x-12:x+13]
   windows[patch]=True
   test=tiny.contour(rgb[patch],1)
   if test is not None and not (forbidden[patch]&test).any():contours[patch]|=test
  for j in range(1,n+1):
   if (uid,j) not in targets:continue
   region=marks==j;size=region.sum()
   result.append(dict(id=uid,region=j,area=int(size),uncovered=int((region&~base[i]).sum()),eligible=idx[uid],peak_on_target=float(a[region].max()),possible_by_size=int(size>=6),possible_by_spacing=int(2*(region&~forbidden).sum()>=size),window_intersection=int((region&windows).any()),coarse_intersection=int((region&contours).any())))
assert len(result)==len(targets)==61
save('misses.csv',result)
keep=result
for key in ['eligible','possible_by_size','possible_by_spacing','window_intersection','coarse_intersection']:
 keep=[r for r in keep if r[key]];print(key,len(keep))
print('eligible where A reaches 0.5 on target',sum(r['eligible'] and r['peak_on_target']>=.5 for r in result))

