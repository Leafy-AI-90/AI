"""Append archives to the stable first batch. Preserve image bytes and source labels."""
from assemble import features,save
from pathlib import Path
import io,os,hashlib,json,csv,collections
import numpy as np
from PIL import Image

def table(path):
 with open(path,encoding='utf8',newline='') as f:return list(csv.DictReader(f))

def main():
 rows=table('evidence/batch_one.csv')[:100]
 info=table('evidence/integrity.csv')[:100]
 assert len(rows)==len(info)==100 and rows[-1]['id']=='A0100'
 existing=set()
 vec=[]; hashes=[]
 for r,q in zip(rows,info):
  data=Path(r['path']).read_bytes()
  assert hashlib.sha256(data).hexdigest()==q['sha256']
  existing.add(q['sha256'])
  size,thumb,ph=features(data)
  vec.append(thumb[0]);hashes.append(ph[0])
 more=json.loads(Path('evidence/zenodo_files.json').read_text())
 omitted=[]
 for item in more:
  f=Path(item['path']);b=f.read_bytes()
  sha=hashlib.sha256(b).hexdigest()
  assert sha==item['sha256']
  name=item['member']
  azis=name.startswith('golden_standard/normal/')
  assert azis or name.startswith('images/train/healthy/')
  size,thumb,ph=features(b)
  corr=np.asarray(vec)@thumb.T
  dist=np.count_nonzero(np.asarray(hashes)[:,None,:]!=ph[None,:,:],axis=-1)
  if sha in existing or corr.max()>=.94 or dist.min()<=5:
   k=np.argmax(corr)//8 if corr.max()>=.94 else np.argmin(dist)//8
   omitted.append(dict(member=name,reason='exact' if sha in existing else 'potential near-copy',related=rows[k]['id'],score='corr %.5f pHash distance %d'%(corr[k].max(),dist[k].min())))
   continue
  vec.append(thumb[0]);hashes.append(ph[0]);existing.add(sha)
  ident='A%04d'%(len(rows)+1)
  dst='images/'+ident+'.jpg'
  if not Path(dst).exists():
   try:os.link(f,dst)
   except OSError:Path(dst).write_bytes(b)
  assert Path(dst).read_bytes()==b
  record='20838112' if azis else '25471803'
  source='Azis, Fadlil & Sutikno | expert set' if azis else 'Vallejos Rodríguez | Copallín v1'
  label='normal' if azis else 'healthy'
  note='source expert-labelled class' if azis else 'Peru, train, '+item['stage']+', source agronomist-reviewed class'
  rows.append(dict(id=ident,path=dst,source=source,source_url='https://zenodo.org/records/'+record,license='CC BY 4.0',label=label,
                   notes=f"{item['archive']} / {name} | DOI 10.5281/zenodo.{record} | {note}, human vetting pending"))
  info.append(dict(id=ident,member=name,width=size[0],height=size[1],sha256=sha,git_blob='',bytes=len(b)))
 assert len(rows)==len(existing)==len(info)
 assert len(rows)+len(omitted)==100+len(more)
 if omitted:save('evidence/zenodo_omitted.csv',omitted)
 save('evidence/integrity.csv',info)
 save('evidence/all_before_crosscheck.csv',rows)
 print('Counts',collections.Counter(r['source'] for r in rows),len(omitted),len(rows))
 print('bytes',sum(int(i['bytes']) for i in info),'dims',collections.Counter((int(i['width']),int(i['height'])) for i in info))
 print('Peru counts',sum('vegetative' in r['notes'] for r in rows),sum('reproductive' in r['notes'] for r in rows))
 print('omissions',omitted[:6])
if __name__=='__main__':main()
