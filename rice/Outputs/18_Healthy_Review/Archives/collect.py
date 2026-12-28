"""Download bounded ZIP ranges for normal and healthy photos. No extraction of paths."""
from archive_index import *
from PIL import Image
import csv,hashlib,zlib,struct,random
def payload(data,offset,info):
 head=data[offset:offset+30]
 assert head[:4]==b'PK\x03\x04'
 fn,extra=struct.unpack_from('<HH',head,26)
 assert data[offset+30:offset+30+fn].decode()==info.filename
 loc=offset+30+fn+extra
 raw=data[loc:loc+info.compress_size]
 assert info.compress_type in (0,8)
 blob=zlib.decompress(raw,-15) if info.compress_type==8 else raw
 assert info.file_size==len(blob) and info.CRC==zlib.crc32(blob)
 image=Image.open(io.BytesIO(blob));image.verify()
 return blob

def selected():
 meta={r['path']:r for r in csv.DictReader(open('evidence/Peru_metadata.csv',encoding='utf8'))}
 by_stage={'vegetative':[],'reproductive':[]}
 for f in sorted(sources(),key=lambda f:f['key']):
  if 'golden' in f['key']:
   normal=sorted([i for i in members(f) if i.filename.startswith('golden_standard/normal/') and i.filename.lower().endswith('.jpg')],key=lambda i:i.header_offset)
   assert len(normal)==72
   for j in range(0,len(normal),5):yield f,[(i,{}) for i in normal[j:j+5]]
  else:
   for i in members(f):
    row=meta[i.filename]
    if row['file_format']=='JPG' and row['split']=='train' and row['class']=='healthy' and row['expert_review']=='confirmed':
     by_stage[row['phenological_stage']].append((f,i,row))
 for stage,count in [('vegetative',18),('reproductive',10)]:
  opts=sorted(by_stage[stage],key=lambda item:item[1].filename)
  for j in range(count):
   f,i,row=opts[int((j+.5)*len(opts)/count)]
   yield f,[(i,row)]

def fetch(work):
 f,chunk=work
 start=chunk[0][0].header_offset
 last=chunk[-1][0]
 end=min(f['size']-1,last.header_offset+last.compress_size+800)
 out=[]
 raw=None
 for i,meta in chunk:
  key=Path('evidence/cache')/(Path(i.filename).stem+'.blob')
  if not key.exists():
   if raw is None:raw=retrieve(f,start,end)
   blob=payload(raw,i.header_offset-start,i)
   if meta:assert hashlib.sha256(blob).hexdigest()==meta['sha256']
   key.write_bytes(blob)
  blob=key.read_bytes()
  assert i.CRC==zlib.crc32(blob)
  if meta:assert hashlib.sha256(blob).hexdigest()==meta['sha256']
  out.append(dict(archive=f['key'],member=i.filename,path=str(key),stage=meta.get('phenological_stage',''),sha256=hashlib.sha256(blob).hexdigest()))
 print('Verified',f['key'],start,len(out),flush=True)
 return out

if __name__=='__main__':
 Path('evidence/cache').mkdir(exist_ok=True)
 groups=list(selected())
 entries=[]
 with ThreadPoolExecutor(3) as p:
  futures=[p.submit(fetch,g) for g in groups]
  for task in futures:
   try:entries.extend(task.result())
   except Exception as exc: print('Failed block',exc,flush=True)
 Path('evidence/zenodo_files.json').write_text(json.dumps(entries,indent=2))
 print('Retrieved',len(entries))
