"""Fresh exact identity, rotation, reflection, morphology and prior-screen checks for candidate originals."""
from pathlib import Path
import sys,hashlib,collections,csv,re,datetime,json
import numpy as np
from PIL import Image,ImageOps
here=Path(__file__).resolve().parent
root=here.parent
out=root.parent
sys.path.insert(0,str(root/'Local'))
from inspect_local import read,write,sha,old,thumb,index,prior,difference,similarities
keys='id path source source_url license label notes sha256 width height orientation'.split()
def protections():
 protected,names,vec=index()
 # No usable unused Islam member provided single dominant broad blade coverage.
 unused=read(root/'Local/local_pool.csv')
 extra=read(prior/'Audit/checks.csv')
 prev={r['sha256'] for r in read(root/'Round18_excluded.csv')}
 assert prev<=protected and len(prev)==402
 protected.update(r['sha256'] for r in unused)
 names=names+[r['id'] for r in unused]
 desc=np.concatenate((vec,np.stack([thumb(out/r['photo']) for r in unused])))
 pix={r['rgb_hash'] for r in extra}|{r['rgb_sha256'] for r in read(out/'02_Sources/JournalData/images.csv')}
 ids={r['id'] for r in extra}
 print('Complete protected ledger',len(protected),len(names),len(pix),len(ids))
 np.savez(here/'prior.npz',hash=list(sorted(protected)),names=names,vec=desc,ids=list(sorted(ids)),pixels=list(sorted(pix)))
 status=dict(prior_hashes=len(protected),prior_images=len(names),rgb_hashes=len(pix),previous_reviewed_batch=len(prev),all_18=len(extra))
 (here/'counts.json').write_text(json.dumps(status,indent=2))
def build(final):
 if not (here/'prior.npz').exists():protections()
 files=np.load(here/'prior.npz')
 forbidden=set(files['hash']);prior_ids=set(files['ids']);pix=set(files['pixels'])
 names=files['names'];vec=files['vec']
 rows=[];photos=[];allids=set()
 for source in ['Local','NewSources']:
  file=root/source/'candidates.csv'
  if not file.exists():continue
  for r in read(file):
   uid=r['id'];assert re.fullmatch('[A-Za-z0-9_-]+',uid) and uid not in prior_ids|allids
   allids.add(uid)
   p=(file.parent/r['path']).resolve()
   assert p.is_relative_to(file.parent) and p.is_file(),p
   assert all(r.get(k) for k in keys[:7])
   d=sha(p)
   if r.get('sha256'):assert d==r['sha256']
   with Image.open(p) as src:
    src.verify()
   with Image.open(p) as src:
    exif=src.getexif()
    orient=exif.get(274,1)
    im=ImageOps.exif_transpose(src).convert('RGB')
    px=hashlib.sha256(im.tobytes()).hexdigest()
    capture=str(exif.get_ifd(34665).get(36867,'')).strip('\0 ')
    camera=str(exif.get(272,'')).strip('\0 ')
   photos.append(thumb(p))
   rows.append(dict(id=uid,path=p.relative_to(root).as_posix(),source=r['source'],source_url=r['source_url'],license=r['license'],label=r['label'],notes=r['notes'],
      sha256=d,width=im.width,height=im.height,orientation=orient,pixel_sha256=px,capture=capture,camera=camera))
 if not rows:
  print('No proposed files yet.')
  return
 x=np.stack(photos)
 prev=similarities(x,vec);ph=difference(x,vec)
 matrix=similarities(x,x);dist=difference(x,x)
 np.fill_diagonal(matrix,-1);np.fill_diagonal(dist,64)
 reviewed={x['id']:x['sha256'] for x in read(root/'NewSources/evidence/files.csv')}
 assert len(reviewed)==14
 display={x['id']:x['display'] for x in read(root/'Style_checks.csv')}
 true_dup=[];earlier=set();earlier_pix=set()
 for i,r in enumerate(rows):
  j=prev[i].argmax()
  k=matrix[i].argmax()
  reason=[];potential=[]
  if r['sha256'] in forbidden:reason.append('prior SHA-256')
  if r['pixel_sha256'] in pix:reason.append('prior pixel SHA-256')
  if prev[i,j]>=.90 or ph[i].min()<=5:potential.append('high prior similarity')
  if r['sha256'] in earlier or r['pixel_sha256'] in earlier_pix:reason.append('repeat candidate')
  if (matrix[i,:i]>=.90).any() or (dist[i,:i]<=5).any():potential.append('similar candidate')
  if r['id'] in true_dup:reason.append('manual review hold')
  if reviewed.get(r['id'])!=r['sha256']:reason.extend(potential)
  if display.get(r['id'])!='yes':reason.append('style hold')
  r['coarse_flags']=' | '.join(potential)
  r['audit']='Visually distinct aligned marks and texture' if reviewed.get(r['id'])==r['sha256'] else 'unreviewed'
  earlier.add(r['sha256']);earlier_pix.add(r['pixel_sha256'])
  r.update(prior_match=names[j],prior_corr=round(float(prev[i,j]),6),prior_phash_dist=int(ph[i].min()),phash_nearest=names[ph[i].argmin()],
     similar_candidate=rows[k]['id'] if len(rows)>1 else '',similar_corr=round(float(matrix[i,k]),6) if len(rows)>1 else '',similar_phash_dist=int(dist[i].min()) if len(rows)>1 else '',
     status='withheld' if reason else 'pending',reason=' | '.join(reason))
 write(here/'checks.csv',rows)
 for r in rows:print(*(r[k] for k in ('id','prior_match','prior_corr','prior_phash_dist','similar_candidate','similar_corr','reason')))
 if final:
  output=[{k:r[k] for k in keys} for r in rows if r['status']=='pending']
  write(here/'manifest.csv',output,keys)
  print('Pending human review',len(output),sha(here/'manifest.csv'))
if __name__=='__main__':
 if '--refresh' in sys.argv:protections()
 build('--final' in sys.argv)
