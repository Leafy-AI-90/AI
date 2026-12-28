from pathlib import Path
from zipfile import ZipFile
from PIL import Image, ImageOps, ImageDraw
import io,csv,hashlib,json,re,collections,datetime
import numpy as np
root=Path.cwd();out=root.parents[1];j=out/'02_Sources/JournalData'
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return list(csv.DictReader(open(p,encoding='utf-8-sig')))
def write(p,rows):
 with open(p,'w',newline='',encoding='utf8') as h:
  w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def thumb(b):
 im=Image.open(io.BytesIO(b));im.draft('RGB',(64,64))
 return np.asarray(ImageOps.exif_transpose(im).convert('L').resize((24,24),Image.Resampling.BILINEAR),np.float32)
def desc(x):
 x=x.reshape(len(x),-1)
 x=x-x.mean(1,keepdims=True)
 return x/np.maximum(1,np.linalg.norm(x,axis=1,keepdims=True))
def grid(rows,name,w=125,n=10,m=8):
 for k in range(0,len(rows),n*m):
  outimg=Image.new('RGB',(n*w,m*(w+16)),'#132b36');d=ImageDraw.Draw(outimg)
  for t,r in enumerate(rows[k:k+n*m]):
   x=t%n*w;y=t//n*(w+16)
   im=Image.open(out/r['photo']);im.draft('RGB',(w,w));im=ImageOps.contain(ImageOps.exif_transpose(im),(w,w))
   outimg.paste(im,(x,y));d.text((x+4,y+w),r['id'],fill='white')
  outimg.save(f'{name}_{k//(n*m)+1}.jpg',quality=92)
def ref():
 if Path('ref.npz').exists():
  v=np.load('ref.npz');return set(v['sha']),v['name'],v['vec']
 ext=ZipFile(Path.home()/'Downloads'/'Rice_handoff.zip')
 def table(path):return list(csv.DictReader(io.StringIO(ext.read('Rice_handoff/'+path).decode('utf-8-sig'))))
 primary=table('runs/rice/pairs.csv');extm=table('external/masks.csv')
 sealed={r['image_sha256'] for r in extm if r['split']=='test'}
 print('primary ext sealed',len(primary),len(extm),len(sealed),flush=True)
 refs={};names=set();hashes=set()
 def reg(name,h,b=None):
  hashes.add(h)
  if b and h not in refs:
   assert h==sha(b) and h not in sealed
   refs[h]=(name,thumb(b))
 av=set(ext.namelist())
 for rs,fil,hashcol,pre in [(primary,'photo','sha256','Rice_handoff/'),(extm,'image','image_sha256','Rice_handoff/external/')]:
  for r in rs:
   h=r[hashcol];p=pre+r[fil]
   reg(p,h,ext.read(p) if h not in sealed and p in av else None)
 fs=ZipFile(Path.home()/'Downloads'/'Files.zip')
 for a in fs.namelist():
  if not a.startswith(('Phone','Hasan','Boxes')):continue
  z=ZipFile(io.BytesIO(fs.read(a)))
  for member in z.namelist():
   if member.endswith('.csv'): hashes.update(re.findall('[a-f0-9]{64}',z.read(member).decode('utf-8-sig')))
   if member.lower().endswith(('.jpg','.jpeg','.png')):
    b=z.read(member);h=sha(b)
    if h not in sealed:reg(member,h,b)
 print('preview',len(hashes),len(refs),flush=True)
 for name in ['images.csv','indexed_pairs.csv']:
  for r in read(j/name):
   p=r.get('path') or r['photo'];h=r['sha256']
   if h not in refs and h not in sealed:reg(p,h,(j/p).read_bytes())
 for p in [out/'09_Reviewed/Training/res512/training.csv',out.parent/'RicePilot/Training/split.csv']:
  assert set(r['sha'] for r in read(p))<=hashes
 ids,vec=zip(*refs.values());vec=desc(np.stack(vec))
 print('ref',len(hashes),len(ids),flush=True)
 np.savez('ref.npz',sha=list(hashes),name=list(ids),vec=vec)
 return hashes,ids,vec
def scan():
 records=[];ftrs=[]
 for src,folder in [('Islam','RiceLeafBD/Normal_Leaf'),('Rimi','Rimi'),('Raki','Raki')]:
  for i,p in enumerate(sorted(q for q in (root/folder).glob('*') if q.suffix.lower() in ('.jpg','.jpeg','.png')),1):
   b=p.read_bytes();im=Image.open(io.BytesIO(b));a=np.asarray(im.convert('RGB'),np.int16)
   r,g,bl=a.transpose(2,0,1);green=((g>r)&(g>bl+12)).mean()
   records.append(dict(id=src+f'{i:04}',photo=p.relative_to(out).as_posix(),sha256=sha(b),source=src,width=im.width,height=im.height,green=round(green,4)))
   ftrs.append(thumb(b))
 print('total',len(records),flush=True);write('candidates.csv',records);grid(records[::6],'overview')
 hashes,ids,v=ref()
 x=np.stack(ftrs);u=desc(x);a=np.zeros((len(x),len(x)),np.float32);b=np.zeros((len(x),len(v)),np.float32)
 for m in [x,x[:,:,::-1]]:
  for k in range(4):
   y=desc(np.rot90(m,k,axes=(1,2)))
   np.maximum(a,y@u.T,out=a);np.maximum(b,y@v.T,out=b)
 np.fill_diagonal(a,-1)
 for i,r in enumerate(records):
  r.update(match_sha=int(r['sha256'] in hashes),ref_nearest=ids[b[i].argmax()],ref_corr=round(float(b[i].max()),5),near_id=records[a[i].argmax()]['id'],near_corr=round(float(a[i].max()),5))
 np.save('sim.npy',a);write('review.csv',records)
 print('hashes',sum(r['match_sha']for r in records),'near',b.max(),'intra',np.percentile(a.max(1),[10,25,50,75,90]))
if __name__=='__main__':scan()
