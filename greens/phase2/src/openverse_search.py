from mine import *
import urllib.parse as u
for i,q in enumerate(['choy sum','choi sum','parachinensis','caisim','菜心']):
    try:
        f=BASE/f"openverse{i}.json"
        if not f.exists(): f.write_bytes(get('https://api.openverse.org/v1/images/?'+u.urlencode(dict(q=q,page_size=50,source='flickr',license='by,by-sa,by-nc,by-nc-sa,cc0,pdm'))))
        d=read(f.name)
        print(i,len(d['results']))
        for k,p in enumerate(d['results']):print(i,k,p['title'][:70])
    except Exception as e:print(str(e)[:190])
