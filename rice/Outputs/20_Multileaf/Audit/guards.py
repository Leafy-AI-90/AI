from pathlib import Path
import sys,csv,hashlib,json,io,zipfile,math
from collections import Counter
from PIL import Image,ImageOps
import numpy as np
from scipy.ndimage import label, uniform_filter
here=Path(__file__).resolve().parent
root=here.parent
t=root/'Training'
b=root/'Benchmark'
d=root/'Data'
o=root.parent
def read(p):
 with (root/p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
 with (here/name).open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def meta(p):return json.loads((root/p).read_text(encoding='utf-8-sig'))
def sha(p):
 with (root/p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def image(p):
 with Image.open(p) as im:return ImageOps.exif_transpose(im).convert('RGB')
pairs=[r for r in read('../../RicePilot/Training/split.csv') if r['role'] in ('primary','challenge','external')]
arms=['control','multi']
def guard():
 sys.path.insert(0,str(t))
 import verifier as v
 import torch
 torch.set_num_threads(2)
 nets={k:v.load(k) for k in arms}
 archive={r['id']:r for r in read(d/'manifest.csv') if r['split']!='train'}
 paths={r['id']:o/'02_Sources/JournalData'/r['path'] for r in read('../09_Reviewed/Benchmark/res512_screen.csv')}
 old={r['id']:r for r in read('../17_Multiscale/Blind/Benchmark/screen_photos.csv')}
 data=read(b/'photos.csv')
 assert len(data)==970==len({(r['id'],r['group']) for r in data})
 z=zipfile.ZipFile(Path.home()/'Downloads/Rice_handoff.zip')
 results=[]
 for group in ['screen','benchmark','archive']:
  rows=[r for r in data if r['group']==group]
  if group!='archive':
   src=o/('17_Multiscale' if group=='screen' else '15_Boundaries')/'Maps'
   aa,cc=[np.load(src/f'{k}_{group}.npy',mmap_mode='r') for k in ('A','context')]
   assert [r['id'] for r in rows]==meta(src/f'A_{group}.json')['ids']
  else:assert {r['id'] for r in rows}==set(archive)
  for i,q in enumerate(rows):
   uid=q['id'];active=int(q['joint_veto'])
   if group=='screen':
    assert [q[k] for k in ('A_filtered','combined','joint_veto','label')]==[old[uid][k] for k in ('A','C','current','label')]
   if group=='archive':
    with np.load(b/'Cache'/f'{uid}.npz') as m:a,c=m['a'],m['c']
   else:a,c=aa[i],cc[i]
   core=a>=.9;n=int(core.sum());p=[];scores={};temp=None;agree=None
   if not active:why='no alert'
   elif not 0<n<=1024:why='area'
   else:
    if group=='archive':im=image(d/archive[uid]['path'])
    elif group=='screen':im=image(paths[uid])
    else:
     assert uid==pairs[i]['id']
     im=image(io.BytesIO(z.read('Rice_handoff/'+pairs[i]['photo'])))
    rgb=np.asarray(im.resize((512,512),Image.Resampling.BICUBIC))
    red=uniform_filter(rgb[:,:,0].astype('float32')-rgb[:,:,1],3)
    temp=float(red[a>=.5].max())
    y,x=np.where(core)
    agree=float(np.median(c[y//2,x//2]))
    if temp>=32 or np.median(red[core])>6:why='warm'
    elif agree>=.9:why='agreement'
    else:
     ids,count=label(core,np.ones((3,3)))
     for j in range(1,count+1):
      y,x=np.where(ids==j)
      if len(x)<8:continue
      hi=np.argmax(a[y,x]);p.append((y[hi],x[hi]))
      mid=np.argmin((y-y.mean())**2+(x-x.mean())**2)
      if len(x)>=64 and abs(y[mid]-y[hi])+abs(x[mid]-x[hi])>6:p.append((y[mid],x[mid]))
     why='local' if 1<=len(p)<=16 else 'components'
     if why=='local':
      padded=np.pad(rgb,((52,52),(52,52),(0,0)),mode='reflect')
      patches=torch.tensor(np.stack([padded[y:y+104,x:x+104] for y,x in p]))
      for k in arms:
       scores[k]=float(v.scores(nets[k],patches).max())
       assert abs(scores[k]-float(q[k+'_score']))<1e-5
   assert why==q['reason'],(uid,why,q)
   for k in arms:assert int(q[k])==int(q[k+'16'])==int(active and scores.get(k,1)>=.25)
   results.append(dict(group=group,id=uid,label=q['label'],initial=active,core=n,max_warmth=temp,context=agree,points=len(p),guard=why,control=q['control'],multi=q['multi'],**{k+'_p':scores.get(k,'') for k in arms}))
  print(group,len(rows),Counter((r['label'],r['guard']) for r in results if r['group']==group),flush=True)
 save('eligibility.csv',results)
if __name__=='__main__':guard()

