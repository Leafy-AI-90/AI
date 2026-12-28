import json,subprocess,urllib.parse as u,time
from pathlib import Path
def fetch(api,args):
    url=api+'?'+u.urlencode(args)
    try:return json.loads(subprocess.check_output(['curl','-fsSL','--max-time','18','-A','LeafyAIStudent/1.0 (https://github.com/Leafy-AI-90/AI)',url]))
    except Exception as e:print(str(e)[:120]);return {}
for term in ['"choy sum"','"flowering chinese cabbage"','"caisim"','"Brassica rapa" AND image','"caixin" AND images']:
    data=fetch("https://api.datacite.org/dois",{'query':term,'resource-type-id':'dataset','page[size]':60})
    print(term, data.get("meta",{}).get("total"))
    for item in data.get('data',[]):
        t=item['attributes']['titles'][0]['title']
        if any(i in t.lower() for i in ['imag','photo','classific','choy sum','leaf','variet']):print(item['id'],t[:130])
for q in ['choy sum','caisim','sawi','choysum','brassica rapa']:
    data=fetch("https://www.kaggle.com/api/v1/datasets/list",{'search':q})
    print(q,[(d['ref'],d['title']) for d in data][:12])
for i,q in enumerate(['choy sum','choi sum','caisim','choysum','菜心','cai xin','flowering chinese cabbage','sawi bunga','parachinensis']):
    data=fetch("https://api.inaturalist.org/v1/observations",{'q':q,'taxon_id':47204,'per_page':200,'photos':'true'})
    print(q,data.get('total_results'),[(r['id'],r.get('taxon',{}).get('name','')) for r in data.get('results',[])][:4])
    if data.get('results'):Path(f'sources/search{i}.json').write_text(json.dumps(data))
    time.sleep(1)
