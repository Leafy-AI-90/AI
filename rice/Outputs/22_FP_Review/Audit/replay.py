"""Independent native screen alert reconstruction from paired probabilities."""
from pathlib import Path
from PIL import Image,ImageOps
import io,sys,hashlib,json,csv,time
import numpy as np
from scipy.ndimage import label
here=Path(__file__).resolve().parent
core=here.parent/'Core'
out=here.parents[1]
prior=out/'17_Multiscale'
sys.path.insert(0,str(prior/'Blind/Benchmark'))
import live_extra as ref
def read(path):
 with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def digest(b):return hashlib.sha256(b).hexdigest()
def maps(tag,ids):
 path=prior/'Maps'/f'{tag}_screen.npy'
 d=json.loads(path.with_suffix('.json').read_text())
 with path.open('rb') as f:
  h=hashlib.sha256()
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 assert h.hexdigest()==d['map_sha'] and ids==d['ids'] and d['live_decode']
 return np.load(path,mmap_mode='r')
def extract():
 rows=read(out/'09_Reviewed/Benchmark/res512_screen.csv')
 ids=[r['id'] for r in rows]
 hashes={r['id']:r['full_rgb_sha'] for r in read(prior/'Benchmark/input_check.csv') if r['group']=='screen'}
 a,c=[maps(k,ids) for k in ['A','context']]
 _,extra=ref.fixed()
 data={};counts=[]
 for j,r in enumerate(rows):
  uid=r['id']
  if r['source_label']!='Healthy':continue
  # Any 128 guard alert requires at least one A-positive location.
  if a[j].max()<.9:continue
  with Image.open(out/'02_Sources/JournalData'/r['path']) as f:
   im=ImageOps.exif_transpose(f).convert('RGB')
  assert digest(im.tobytes())==hashes[uid]
  mask=ref.old.filtered(a[j],c[j],im,128)[0]
  cc,n=label(mask,np.ones((3,3)))
  area=np.bincount(cc.ravel(),minlength=n+1)
  active=(cc!=0)&(area[cc]>=8)
  if not active.any() or ref.fusion.decision(im,a[j],c[j],mask) or extra.veto(im,a[j],c[j],None,None):continue
  data[uid]=active
  counts.append(dict(id=uid,regions=int((area[1:]>=8).sum()),pixels=int(active.sum()),smaller_excluded=int(mask.sum()-active.sum())))
 truth={r['id'] for r in read(prior/'Blind/Benchmark/screen_photos.csv') if r['label']=='Healthy' and r['current']=='1'}
 assert truth==set(data) and len(data)==108
 with (here/'reconstructed.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=counts[0]);w.writeheader();w.writerows(counts)
 np.savez_compressed(here/'reconstructed.npz',**data)
 print('Replayed',len(data),sum(r['regions'] for r in counts),sum(r['pixels'] for r in counts),flush=True)
def compare():
 rr=read(core/'regions.csv')
 byid={uid:[r for r in rr if r['image_id']==uid] for uid in {r['image_id'] for r in rr}}
 report=[]
 with np.load(here/'reconstructed.npz') as z:
  assert set(z.files)==set(byid)
  for uid in sorted(byid):
   items=byid[uid];refmask=z[uid];cc,n=label(refmask,np.ones((3,3)))
   paths={r['trigger'] for r in items}
   mask=np.zeros_like(refmask)
   for path in paths:
    mask|=np.array(Image.open(core/path).convert('L'))>0
   diff=int((mask!=refmask).sum())
   areas=sorted(int(r['area']) for r in items)
   assert not diff and areas==sorted(np.bincount(cc.ravel())[1:].tolist()),uid
   report.append(dict(image_id=uid,components=n,trigger_pixels=int(refmask.sum()),different=diff))
 with (here/'mask_parity.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=report[0]);w.writeheader();w.writerows(report)
 print('All equal:',len(report),len(rr),flush=True)
if __name__=='__main__':
 if '--compare' not in sys.argv:extract()
 if (core/'regions.csv').exists():compare()
