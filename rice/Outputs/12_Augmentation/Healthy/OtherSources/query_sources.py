import urllib.request as u,json,concurrent.futures as c,pathlib
def fetch(t):
 id,v=t
 for suffix in [f"files?folder_id=root&version={v}",f"versions/{v}"]:
  try:
   url=f"https://data.mendeley.com/public-api/datasets/{id}/"+suffix
   d=u.urlopen(u.Request(url,headers={'User-Agent':'Mozilla/5.0','Accept':'application/json','Referer':f'https://data.mendeley.com/datasets/{id}/{v}'}),timeout=20).read()
   doc=json.loads(d)
   files=doc if type(doc)==list else doc['files']
   pathlib.Path(id+'.json').write_text(json.dumps(files,indent=2))
   print(id,[(f['filename'],f.get('size')) for f in files][:10],flush=True);break
  except Exception as e:print(id,e,flush=True)
with c.ThreadPoolExecutor(4) as w:list(w.map(fetch,[('kx9rx8p2mz',1),('hx6f852hw4',2),('jw7hp6r5gj',1)]))

