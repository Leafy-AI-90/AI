from net import *
from PIL import ImageOps,ImageDraw
root=Path(__file__).resolve().parents[1]
ann=root/'03_Annotations'
jd=root/'02_Sources/JournalData'
def read(p):
 with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def fp(im):
 a=np.array(im.convert('L').resize((32,32)),np.float32);a-=a.mean()
 return (a/max(np.linalg.norm(a),1e-5)).flatten()
def rows():
 lookup={r['id']:r for r in read(jd/'dedup_review.csv')}
 for src in ['Photos','Boxes','Rifat']:
  folder=ann/src
  for r in sorted(read(folder/'manifest.csv'),key=lambda r:r['id']):
   if src=='Photos' and r['status']!='partial_visual_trace':continue
   if src=='Boxes' and r['quality']!='reviewed_partial':continue
   uid=r['id'];reason=''
   if src=='Rifat':
    if lookup[uid]['status']!='review':reason='duplicate or conflict'
    if uid in ['Rifat0298','Rifat0497','Rifat0199']:reason='edge or weak boundary'
   paths=[folder/r[k] for k in (('photo','mask','ignore_mask') if src=='Boxes' else ('image','mask','valid'))]
   im,m,v=[Image.open(p).convert(c) for p,c in zip(paths,['RGB','L','L'])]
   if src=='Boxes':v=ImageOps.invert(v)
   assert im.size==m.size==v.size
   for q in [m,v]:assert set(np.unique(q))=={0,255}
   assert np.all(np.asarray(m)<=np.asarray(v)) and np.any(np.asarray(v)>np.asarray(m))
   raw=jd/r['original'] if src=='Rifat' else paths[0]
   if src=='Rifat':assert digest(raw.read_bytes())==r['sha256']
   else:assert digest(raw.read_bytes())==r['compact_sha256']
   yield src,uid,im,m,v,raw,paths,reason
def build(out,d):
 known=set(r['sha'] for r in d.rows)|set(r['image_sha256'] for r in d.ext)
 f=[];labels=[];rgb=set()
 def add(im,uid):
  f.append(fp(im));labels.append(uid);rgb.add(digest(im.tobytes()))
 for r in d.rows:add(Image.open(io.BytesIO(d.read(r['photo']))).convert('RGB'),r['id'])
 pool=[];audit=[]
 for src,uid,im,m,v,raw,paths,reason in rows():
  orig=Image.open(raw).convert('RGB')
  h=digest(raw.read_bytes())
  if h in known or digest(orig.tobytes()) in rgb:reason='duplicate'
  a=fp(orig).reshape(32,32)
  rot=np.stack([np.rot90(b,k).flatten() for b in (a,a.T) for k in range(4)])
  score=(np.stack(f)@rot.T).max(1);nearest=labels[score.argmax()]
  if score.max()>=.88 and not reason:reason='similar view hold'
  def reduce(z):return np.asarray(z.resize((256,256),Image.Resampling.NEAREST))>127
  y=reduce(m);b=reduce(v);npix=int(y.sum());nneg=int((b&~y).sum())
  if min(npix,nneg)<6:reason='too small on training grid'
  if not reason:
   add(orig,uid);known.add(h);pool.append((prep(im),y,b,uid))
  audit.append(dict(id=uid,source=src,status=reason or 'fit',positive=npix,negative=nneg,nearest=nearest,correlation=round(float(score.max()),5),hash=h,image=paths[0].relative_to(root).as_posix(),mark=paths[1].relative_to(root).as_posix(),valid_or_ignore=paths[2].relative_to(root).as_posix(),invert=int(src=='Boxes'),mask_sha=digest(paths[1].read_bytes()),scope_sha=digest(paths[2].read_bytes())))
 savecsv(out/'additional.csv',audit)
 print(Counter((r['source'],r['status']) for r in audit),flush=True)
 pool.sort(key=lambda x:digest(x[3].encode()))
 assert 0<len(pool)<=160
 X,Y,V,ids=zip(*pool)
 savecsv(out/'exposures.csv',[dict(batch=k+1,id=ids[k%len(ids)]) for k in range(160)])
 return torch.stack(X),torch.tensor(np.stack(Y))[:,None].float(),torch.tensor(np.stack(V))[:,None].float()

