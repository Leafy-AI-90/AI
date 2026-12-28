"""Read source catalogues and retain credit, revision, grouping and raw checksums."""
import csv,json,html,hashlib,subprocess,re,sys,io
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageOps,ImageDraw

BASE=Path("sources")
def clean(t):
    return " ".join(html.unescape(re.sub("<[^>]+>", " ", t)).split())
def read(p):
    return json.loads((BASE/p).read_text(encoding="utf8"))
def save(p, rows):
    with Path(p).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def get(url):
    return subprocess.check_output(["curl","-A","LeafyAIStudent/1.0 (https://github.com/Leafy-AI-90/AI)","-fsSL","--max-time","35",url],stderr=subprocess.DEVNULL)
def grab(r):
    f=Path("photos")/(r["id"]+".jpg")
    if not r["reason"]:
        for url in dict.fromkeys([r["url"],r["fallback"]]):
            if not url: continue
            try:
                if f.exists():
                    b=f.read_bytes()
                    old=BASE/"downloads.csv"
                    if old.exists():
                        item=next((t for t in csv.DictReader(old.open(encoding='utf8')) if t["id"]==r["id"]),None)
                        if item: url=item["used"]
                else: b=get(url)
                im=ImageOps.exif_transpose(Image.open(io.BytesIO(b))).convert("RGB")
                if not f.exists(): f.write_bytes(b)
                r.update(w=im.width,h=im.height,used=url,sha=hashlib.sha256(b).hexdigest(),rgb=hashlib.sha256(im.tobytes()).hexdigest())
                return r
            except Exception as e:
                print(r['id'],type(e).__name__,flush=True)
        r["reason"]="Unavailable"
    return r

def sheet(rows,out,cols=5,tw=212,th=180):
    grid=Image.new('RGB',(cols*tw,((len(rows)+cols-1)//cols)*(th+22)),'#f3f3f3')
    d=ImageDraw.Draw(grid)
    for i,r in enumerate(rows):
        x,y=i%cols*tw,i//cols*(th+22)
        im=ImageOps.exif_transpose(Image.open("photos/"+r["id"]+".jpg")).convert("RGB")
        im.thumbnail((tw-3,th-2))
        grid.paste(im,(x+(tw-im.width)//2,y))
        d.text((x+5,y+th),r['id']+' '+r['prior'],fill='black')
    grid.save(out,quality=92)

def main():
    old={r["url"].split("/")[-2]:r for r in csv.DictReader(open(BASE/"prior.csv",encoding="utf8"))}
    rows={}
    for name in sorted(BASE.glob('inat*.json')):
        for obs in read(name.name)["results"]:
            for p in obs["photos"]:
                key='I'+str(p['id'])
                if key in rows: continue
                url=p['url']
                prior=old.get(str(p['id']),{})
                reason='' if p['license_code'] in ('cc-by-nc','cc-by','cc-by-sa','cc0','cc-by-nc-sa') else 'No eligible photo licence'
                rows[key]=dict(id=key,source='iNaturalist',title=obs.get('taxon',{}).get("name","")+' '+str(obs["id"]),
                   creator=p['attribution'],license=p['license_code'] or '',page='https://www.inaturalist.org/observations/'+str(obs['id']),
                   group="observer_"+str(obs['user']['id']),prior=prior.get('review','')+' '+prior.get('split',''),url=url.replace('/square.','/large.'),fallback=url.replace('/square.','/medium.'),reason=reason,used='',sha='',rgb='',w='',h='')
    for name in sorted(BASE.glob('commons*.json')):
        for p in read(name.name)['query']['pages'].values():
            if not p.get('imageinfo'):continue
            a=p['imageinfo'][0]
            ext=a['extmetadata']
            credit=clean(ext.get('Artist',{}).get("value",""))
            key='W'+str(p["pageid"])
            reject=p["pageid"] in [50667171,19353091,19353094,95363930,55063334,110187746,110187747,26864381,98452345,18671579,16456468]
            lic=ext.get("LicenseShortName",{}).get("value","")
            reason='Prepared food' if reject else '' if credit and lic.startswith(('CC BY','CC0','Public domain')) else 'Check rights'
            rows[key]=dict(id=key,source='Wikimedia',title=p["title"][5:],creator=credit,license=lic,page=a["descriptionurl"],group=credit,prior='',url=a.get('thumburl',a['url']),fallback=a['url'] if a['size']<20000000 else '',reason=reason,used='',sha='',rgb='',w='',h='')
    with ThreadPoolExecutor(4) as pool:
        records=list(pool.map(grab,rows.values()))
    save(BASE/"downloads.csv",records)
    good=[r for r in records if r["sha"]]
    print(len(records),len(good),flush=True)
    for start in range(0,len(good),30):
        sheet(good[start:start+30],BASE/f'contact_{start//30}.jpg')

if __name__=='__main__':main()
