import urllib.request as u,json,concurrent.futures as c,pathlib,re
def fetch(t):
 id,v=t
 try:
  url=f"https://data.mendeley.com/datasets/{id}/{v}"
  d=u.urlopen(u.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=20).read().decode()
  print(id,len(d),d.find('filename'),d.find('download_url'),d.find('INITIAL_STATE'),flush=True)
  if 'filename' in d: print(d[d.find('filename')-70:d.find('filename')+240])
  for key in re.finditer(r'"files":\[\{',d):
   files=json.JSONDecoder().raw_decode(d[key.start()+8:])[0]
   if 'filename' in files[0]:
    pathlib.Path(id+'.json').write_text(json.dumps(files,indent=2))
    print(id,[(f['filename'],f.get('size')) for f in files][:10],flush=True);break
 except Exception as e:print(id,e,flush=True)
with c.ThreadPoolExecutor(4) as w:list(w.map(fetch,[('kx9rx8p2mz',1),('hx6f852hw4',2),('jw7hp6r5gj',1)]))
