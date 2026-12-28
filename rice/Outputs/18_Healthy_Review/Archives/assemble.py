from pathlib import Path
import hashlib,json,io,csv,re
import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn
from itertools import combinations

def features(b):
 im=Image.open(io.BytesIO(b))
 im.load()
 im=ImageOps.exif_transpose(im).convert('RGB')
 img=np.asarray(im.resize((32,32)),np.float32)
 vectors=[]
 for a in (img,img[:,::-1]):
  for k in range(4):
   f=np.rot90(a,k,(0,1))
   v=f-f.mean(axis=(0,1),keepdims=True)
   gray=f@np.array([.299,.587,.114])
   ph=dctn(gray,norm='ortho')[:8,:8].ravel()[1:]
   vectors.append((v.ravel()/max(np.linalg.norm(v),1e-6),ph>np.median(ph)))
 return im.size,np.stack([v[0] for v in vectors]),np.stack([v[1] for v in vectors])

def save(name,rows):
 fn=Path(name)
 with fn.with_suffix('.tmp').open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 fn.with_suffix('.tmp').replace(fn)
def main():
 meta=json.loads(Path('evidence/v1.json').read_text())
 order=sorted(meta['files'],key=lambda r:int(re.search(r'\((\d+)\)',r['path'])[1]))
 paths=[]; rows=[];details=[]; vec=[];hashes=[];orig={};excluded=[]
 Path('images').mkdir(exist_ok=True)
 for item in order:
  data=Path('evidence',item['sha']+'.blob').read_bytes()
  assert len(data)==item['size']
  assert hashlib.sha1(('blob %d\0'%len(data)).encode()+data).hexdigest()==item['sha']
  name=item['path']
  sha=hashlib.sha256(data).hexdigest()
  if sha in orig:
   excluded.append(dict(member=name,reason='exact SHA-256',related=orig[sha],score='1'));continue
  orig[sha]=name
  size,thumb,ph=features(data)
  if vec:
   corr=np.asarray(vec)@thumb.T
   dist=np.count_nonzero(np.asarray(hashes)[:,None,:]!=ph[None,:,:],axis=-1)
   if corr.max()>=.94 or dist.min()<=5:
    k=np.argmax(corr)//8 if corr.max()>=.94 else np.argmin(dist)//8
    excluded.append(dict(member=name,reason='potential near-copy',related=paths[k],score='corr %.5f pHash distance %d'%(corr[k].max(),dist[k].min())));continue
  vec.append(thumb[0]);hashes.append(ph[0]);paths.append(name)
  ident='A%04d'%(len(rows)+1)
  path='images/'+ident+'.jpg'
  Path(path).write_bytes(data)
  assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha
  rows.append(dict(id=ident,path=path,source='eimran | IoT-RiceMobileNet v1.0.0',source_url='https://github.com/eimran/IoT-RiceMobileNet/blob/v1.0.0/'+name,license='CC BY 4.0',label='healthy',notes=f'{name} | DOI 10.5281/zenodo.21140529 | Bangladesh field collection | author class only, human vetting pending'))
  details.append(dict(id=ident,member=name,width=size[0],height=size[1],sha256=sha,git_blob=item['sha'],bytes=len(data)))
 save('evidence/omitted.csv',excluded)
 save('evidence/integrity.csv',details)
 save('candidates.csv',rows)
 print('photos',len(rows),'omitted',len(excluded),'dims',set((i['width'],i['height']) for i in details))
 print(excluded)
if __name__=='__main__':main()
