"""Quarantine high-confidence source overlaps, retain full audit keyed by initial IDs."""
from extend import table
from assemble import save,features
from pathlib import Path
import csv,hashlib
import numpy as np
from PIL import Image
from collections import Counter

def screen():
 rows=table('evidence/all_before_crosscheck.csv')
 overlap={r['archive_id']:r for r in table('evidence/field_overlap.csv')}
 assert len(overlap)==100 and set(overlap)=={r['id'] for r in rows[:100]}
 field=table('../Field/candidates.csv')
 def pixels(path):
  with Image.open(path) as im:return np.array(im.convert('RGB'),dtype=np.float32)
 for r in rows[:100]:
  record=overlap[r['id']]
  if record['field_id'] and float(record['full_rgb_correlation'])>=.99:
   a=pixels(r['path'])
   b=pixels(Path('../Field/images')/record['paddy_doctor_name'])
   print('pixel comparison',r['id'],record['field_id'],np.abs(a-b).mean(),np.corrcoef(a.ravel(),b.ravel())[0,1],np.array_equal(a,b))
 kept=[];withheld=[]
 field_vec=[];field_hash=[]
 for f in field:
  _,v,h=features((Path('../Field')/f['path']).read_bytes())
  field_vec.append(v[0]);field_hash.append(h[0])
 field_vec=np.array(field_vec)
 field_hash=np.array(field_hash)
 checks=[]
 for row in rows:
  rec=overlap.get(row['id'])
  _,v,h=features(Path(row['path']).read_bytes())
  c=field_vec@v.T
  d=np.count_nonzero(field_hash[:,None,:]!=h[None,:,:],axis=-1)
  i=np.argmax(c)//8
  checks.append(dict(id=row['id'],nearest=field[i]['id'],max_corr=round(float(c.max()),6),min_phash=int(d.min())))
  if rec and float(rec['full_rgb_correlation'])>=.99:
   row['notes']+=' | likely re-encoding of Paddy Doctor '+rec['paddy_doctor_name']
  if not rec and (c.max()>=.94 or d.min()<=5):
   row['notes']+=' | WITHHELD possible Field resemblance'
   withheld.append(row);continue
  if rec:
   row['source']='IoT-RiceMobileNet | origin unresolved'
   row['license']='CC BY 4.0 (repository claim, verify provenance)'
   row['notes']=row['notes'].replace('Bangladesh field collection','source overlaps Paddy Doctor, origin unresolved')
   row['notes']+=' | AUDIT ONLY, exclude from independent gallery batch'
   withheld.append(row)
  kept.append(row)
 print('Candidates',len(kept),Counter(r['source'] for r in kept),'withheld',len(withheld))
 for sub in ['vegetative','reproductive']:
  print(sub,sum(sub in r['notes'] for r in kept))
 print('bytes',sum(Path(r['path']).stat().st_size for r in kept))
 save('evidence/field_screen.csv',checks)
 save('evidence/audit_only.csv',withheld)
 assert len(withheld)==100
 save('evidence/gallery_batch.csv',kept[100:])
 save('candidates.csv',kept)
if __name__=='__main__':screen()
