from mine import *
import urllib.parse as u
def fetch(name,url):
    f=BASE/name
    if not f.exists():f.write_bytes(get(url))
    return read(name)
for ref in ['cendekialuthfietanz/caisim','egirehani/caisimleaf-pest']:
    try:
        d=fetch(ref.split('/')[1]+'.json','https://www.kaggle.com/api/v1/datasets/view/'+ref)
        print(ref,[(k,str(d.get(k,''))[:700]) for k in ('totalBytes','licenseName','description','licenses')],flush=True)
    except Exception as e:print(e)
d=read('commons_SaySim_flowers_in_the_Philippines.json')
i=1
while d.get('continue') and i<6:
    i+=1
    params=dict(action='query',format='json',generator='categorymembers',gcmtitle='Category:SaySim_flowers_in_the_Philippines',gcmlimit=100,prop='imageinfo',iiprop='url|extmetadata|size',iiurlwidth=1280)
    params.update(d['continue'])
    d=fetch(f'commons_flower{i}.json','https://commons.wikimedia.org/w/api.php?'+u.urlencode(params))
    print(i,len(d.get('query',{}).get("pages",{})),flush=True)
ids=set()
for path in BASE.glob("commons*.json"): ids.update(read(path.name)['query']['pages'])
for j,term in enumerate(['"choy sum"','"choi sum"','"parachinensis"','"choysum"','"caisim"','"菜心"','"flowering chinese cabbage"','"sawi bunga"']):
    params=dict(action='query',format='json',generator='search',gsrsearch=term,gsrnamespace=6,gsrlimit=50,prop='imageinfo',iiprop='url|extmetadata|size',iiurlwidth=1280)
    try:
        data=fetch(f'find{j}.json','https://commons.wikimedia.org/w/api.php?'+u.urlencode(params))
        for key,page in data.get('query',{}).get('pages',{}).items():
            if key not in ids:print(key,page['title'][5:85])
            ids.add(key)
    except Exception as e: print(e)
    print(term,len(ids),flush=True)
