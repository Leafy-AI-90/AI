from mine import *
pages={k:p for f in BASE.glob('find*.json') for k,p in read(f.name).get('query',{}).get('pages',{}).items() if k in ('52691284','71984903','71984908','115875942') and p.get('imageinfo')}
(BASE/'commons_extra.json').write_text(json.dumps(dict(query=dict(pages=pages))))
obs={v['id']:v for f in BASE.glob('search*.json') for v in read(f.name).get("results",[]) if v['id'] in [84400119,37571059,521334]}
(BASE/'inat_extra.json').write_text(json.dumps(dict(results=list(obs.values()))))
main()
