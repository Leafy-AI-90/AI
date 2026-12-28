from pathlib import Path
import requests,json,io,zipfile,collections
here=Path(__file__).resolve().parent
def metadata(tag):
 p=here/(tag+'.json')
 if p.exists():return json.loads(p.read_text())
 if tag=='kx9rx8p2mz':return json.loads((here.parents[1]/'12_Augmentation/Healthy/OtherSources/kx9rx8p2mz.json').read_text())
 for suffix in ('files?folder_id=root&version=1','versions/1'):
  response=requests.get('https://data.mendeley.com/public-api/datasets/'+tag+'/'+suffix,headers={'Accept':'application/json','Referer':'https://data.mendeley.com/datasets/'+tag+'/1'},timeout=18)
  if response.status_code!=200:print(response.status_code);continue
  obj=response.json()
  files=obj if isinstance(obj,list) else obj['files']
  p.write_text(json.dumps(files,indent=2))
  return files
 return []
def get(f,start,end):
 url=f['content_details']['download_url']
 with requests.get(url,headers={'Range':f'bytes={start}-{end}'},timeout=18,stream=True) as resp:
  if resp.status_code!=206:raise RuntimeError((resp.status_code,resp.url[:125]))
  assert resp.headers['Content-Range']==f"bytes {start}-{end}/{f['size']}"
  return resp.content
def inspect(tag):
 rows=metadata(tag)
 print(tag,[(r['filename'],r['size']) for r in rows][:15])
 for i,r in enumerate(rows):
  if not r['filename'].lower().endswith('.zip') or 'aug' in r['filename'].lower():continue
  path=here/(tag+'_'+str(i)+'.index')
  if not path.exists():path.write_bytes(get(r,max(0,r['size']-2000000),r['size']-1))
  z=zipfile.ZipFile(path)
  print(collections.Counter(str(Path(m.filename).parent) for m in z.infolist() if 'health' in m.filename.lower() or 'normal' in m.filename.lower()).most_common(8))
if __name__=='__main__':
 for tag in ('kx9rx8p2mz','g7tcwvshff','zfwkkdj6dk'):
  try:inspect(tag)
  except Exception as exc:print(type(exc),str(exc)[:200])
