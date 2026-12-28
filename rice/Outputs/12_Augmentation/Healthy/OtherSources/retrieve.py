import pathlib,json,zipfile,io,urllib.request as u,concurrent.futures as c,collections,binascii,re
def get(id,name,k):
 f=json.loads(pathlib.Path(id+'.json').read_text())[k]['content_details']
 size=f['size']; url=f['download_url']; path=pathlib.Path(name);path.mkdir(exist_ok=True)
 def block(a,b):
  req=u.Request(url,headers={'Range':f'bytes={a}-{b-1}','User-Agent':'Mozilla/5.0','Referer':f'https://data.mendeley.com/datasets/{id}/1'})
  with u.urlopen(req,timeout=90) as r:
   assert r.status==206 and r.headers['Content-Range']==f'bytes {a}-{b-1}/{size}',(r.status,r.headers['Content-Range'])
   body=r.read();assert len(body)==b-a;return body
 d=block(size-800000,size);(path/'directory.bin').write_bytes(d)
 z=zipfile.ZipFile(io.BytesIO(d)); members=sorted(z.infolist(),key=lambda x:x.header_offset)
 groups=collections.Counter(str(pathlib.PurePosixPath(m.filename).parent) for m in members)
 print(name,groups.most_common(14),flush=True)
 chosen=[m for m in members if re.search(r'(?i)healthy[ _]*(?:leaf)?/',m.filename) and m.filename.lower().endswith(('.jpg','.jpeg','.png')) and '__MACOSX' not in m.filename]
 print(name,len(chosen),[m.filename for m in chosen[:3]],flush=True)
 if not chosen:return
 a=size-len(d)+chosen[0].header_offset;b=size-len(d)+members[members.index(chosen[-1])+1].header_offset if chosen[-1]!=members[-1] else size-len(d)+z.start_dir
 print(name,a,b,flush=True)
 assert b-a<190000000
 raw=io.BytesIO(block(a,b));z.fp=raw
 seen=set()
 for m in chosen:
  m.header_offset+=size-len(d)-a;m._end_offset+=size-len(d)-a
  title=pathlib.PurePosixPath(m.filename).name
  assert title not in seen and re.fullmatch(r'[A-Za-z0-9_ ().-]+',title),title
  seen.add(title)
  data=z.read(m);assert binascii.crc32(data)==m.CRC
  (path/title).write_bytes(data)
 print(name,len(seen),'crc verified',flush=True)
def run(t):
 try:get(*t)
 except Exception as e:
  print(t,e,e.read()[:140] if hasattr(e,'read') else '')
with c.ThreadPoolExecutor(2) as w:list(w.map(run,[('kx9rx8p2mz','Rimi',0),('jw7hp6r5gj','Raki',2)]))

