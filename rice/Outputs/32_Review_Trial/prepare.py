"""Create a verified shared alert dataset from Joint_veto. Keep original artifacts read-only."""
import sys, os, csv, hashlib, json
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi
H=Path(__file__).resolve().parent
O=H.parent
D=O/'24_Vetted_Training'
M=O/'17_Multiscale/Maps'
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def decode(im):
 with Image.open(im) as pic:return ImageOps.exif_transpose(pic).convert('RGB')
def compact(im):return np.asarray(im.resize((512,512),Image.Resampling.BICUBIC))
def proposals(raw):
 lab,n=ndi.label(raw,np.ones((3,3),bool))
 sizes=np.bincount(lab.ravel())
 items=[(-int(sizes[k]),y.start,x.start,k) for k,(y,x) in enumerate(ndi.find_objects(lab),1) if sizes[k]>=8]
 lut=np.zeros(n+1,np.int16)
 for i,(_,_,_,k) in enumerate(sorted(items),1):lut[k]=i
 return lut[lab]
def main(early=False):
 rows=read(O/'09_Reviewed/Benchmark/res512_screen.csv')
 controls={r['id']:r for r in read(O/'20_Multileaf/Benchmark/controls.csv') if r['group']=='screen'}
 assert len(controls)==len(rows)==894
 sizes=defaultdict(list)
 for r in read(D/'Regions/regions.csv'):
  if r['group']=='screen':sizes[r['id']].append(int(r['area']))
 masks=defaultdict(list)
 for r in read(D/'Decisions/regions.csv'):
  p=O/'22_FP_Review'/r['mask']
  assert sha(p)==r['mask_sha256']
  masks[r['image_id']].append((int(r['region_id'].rsplit('-R',1)[1]),p))
 if not early:
  sys.path[:0]=[str(O/'17_Multiscale/Fusion'),str(O/'17_Multiscale/Blind')]
  import fusion,importlib.util,time
  spec=importlib.util.spec_from_file_location("joint_extra",O/"17_Multiscale/Blind/veto.py")
  veto=importlib.util.module_from_spec(spec);spec.loader.exec_module(veto)
  for i in range(300):
   if all((M/f"{k}_screen.npy").exists() for k in ("A","context")):break
   time.sleep(4)
  fusion.candidate.torch.set_num_threads(1)
  def load(k):
   p=M/(k+'_screen.npy')
   meta=json.loads(p.with_suffix('.json').read_text())
   assert meta['ids']==[r['id'] for r in rows]
   assert sha(p)==meta['map_sha']
   return np.load(p,mmap_mode='r')
  a,c=load('A'),load('context')
 n=108 if early else 559
 ids=[]; rgb=np.empty((n,512,512,3),np.uint8);lm=np.zeros((n,128,128),np.int16)
 for j,r in enumerate(rows):
  k=r['id']; q=controls[k];idx=len(ids)
  if early and k not in masks:continue
  im=decode(O/'02_Sources/JournalData'/r['path'])
  assert hashlib.sha256(im.tobytes()).hexdigest()==q['rgb_sha']
  if not early:
   if j%100==0: print('scoring',j,flush=True)
   flag=bool(fusion.screen_flags(im,a[j],c[j])['joint'] and not veto.veto(im,a[j],c[j],None,None))
   assert flag==bool(int(q['joint_veto'])), k
   if not flag:continue
   lm[idx]=proposals(fusion.candidate.filtered(a[j],c[j],im,128)[0])
  if k in masks:
   check=np.zeros((128,128),np.int16)
   for t,p in masks[k]:check[np.asarray(Image.open(p).convert('L'))>127]=t
   if early:lm[idx]=check
   assert np.array_equal(check,lm[idx])
  assert np.bincount(lm[idx].ravel())[1:].tolist()==sizes[k],k
  ids.append(k);rgb[idx]=compact(im)
  if len(ids)%100==0:print('prepared',len(ids),flush=True)
 assert len(ids)==n
 dest=H/('reviewed.npz' if early else 'alerts.npz')
 tmp=H/('part_'+dest.name)
 np.savez(tmp,ids=ids,rgb=rgb,labelmap=lm)
 tmp.replace(dest)
 print(dest,len(ids),int(sum(m.max() for m in lm)),sha(dest))
if __name__=='__main__':main('--review' in sys.argv)
