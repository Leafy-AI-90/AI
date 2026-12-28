"""Verify this checkout or rebuild its offline galleries from pinned source files."""
import argparse,csv,hashlib,json,re,subprocess,sys,os
from pathlib import Path
from urllib.parse import urlsplit
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(b):return hashlib.sha256(b).hexdigest()
def check(b,msg):
    if not b:raise ValueError(msg)
def verify():
    d=read('phase3/review/drafts.json')
    parent=Path('phase3/data/review.json')
    check(sha(parent.read_bytes())==d['parent'],'Mismatched original review')
    src=read(parent)
    check(src['version']=='3acb19ac8c3b','Unexpected Phase 2 review')
    check(sum(l['state']=='accept' for p in src['photos'] for l in p['leaves'])==108,'Approval count changed')
    old={p['id']:p for p in src['photos']}
    check(sha(json.dumps(d['photos'],sort_keys=True).encode())[:12]==d['version']=='48319aeae928','Changed queue')
    counts=[l for p in d['photos'] for l in p['leaves']]
    check(len(counts)==474 and len(set(p['id'] for p in d['photos']))==47 and sum('revision' in l for l in counts)==1,'Unexpected counts')
    for p in d['photos']:
        check(p['locked']==old[p['id']]['leaves'] and p['sha']==old[p['id']]['sha'],p['id'])
    for rel in ('phase3/review/Review.html','phase3/review/Review-online.html'):
        path=Path(rel)
        if path.exists():
            body=path.read_text(encoding='utf-8-sig').split('const data=',1)[1]
            data=json.JSONDecoder().raw_decode(body)[0]
            for item in data['photos']:
                item.pop('thumb');item.pop('src')
            check(data==d,'Gallery data mismatch')
    manifest=Path('handoff/files.csv')
    if manifest.exists():
        for f in csv.DictReader(manifest.open(encoding='utf8')):
            path=Path(f['path'])
            check(path.is_file(),'Missing file '+str(path))
            b=path.read_bytes()
            # The snapshot was built on Windows. Generated JSON can use LF on POSIX.
            if path.suffix=='.json' and sha(b)!=f['sha256']:
                b=b.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
            check(sha(b)==f['sha256'],'Changed published file '+str(path))
    print('Verified 108 accepted targets, 473 new proposals, one revision and all locked references.')
def get_photo(r):
    key=r['id']
    check(re.fullmatch('[IW][0-9]+',key),key)
    file=Path('phase2/photos')/(key+'.jpg')
    if file.exists():
        check(sha(file.read_bytes())==r['sha'],'Existing source differs '+key)
        return
    u=urlsplit(r['used'])
    check(u.scheme=='https' and u.hostname in {'thumb.wikimedia.org','upload.wikimedia.org','inaturalist-open-data.s3.amazonaws.com'},key)
    b=subprocess.check_output(['curl','-fsSL','--proto','=https','--retry','2','--retry-max-time','60','--max-time','45','-A','LeafyAIStudent/1.0 (https://github.com/Leafy-AI-90/AI)',r['used']])
    check(sha(b)==r['sha'],'Content changed for '+key)
    with file.open('xb') as f:f.write(b)
def run(folder,*args):
    subprocess.run([sys.executable,'-B',*args],cwd=folder,check=True)
def validation():
    import io,base64
    import numpy as np
    from PIL import Image,ImageOps,ImageFilter
    root=Path('phase3')
    run=root/'runs/grouped96'
    def image64(im,kind):
        buf=io.BytesIO()
        im.save(buf,format=kind,quality=92)
        return 'data:image/'+kind.lower()+';base64,'+base64.b64encode(buf.getvalue()).decode()
    def edge(a):
        raw=Image.fromarray(a.astype('uint8')*255)
        padded=ImageOps.expand(raw,border=1,fill=0).filter(ImageFilter.MinFilter(3))
        return a & (np.asarray(padded)[1:-1,1:-1]==0)
    def table(f):
        with f.open(encoding='utf8',newline='') as stream:
            return {r['name']:r for r in csv.DictReader(stream)}
    manifest=table(root/'data/manifest.csv')
    details=table(run/'boundary.csv')
    assets={};cases=[]
    for k,item in table(run/'counts.csv').items():
        r=manifest[k];photo=r['photo']
        gt=np.asarray(Image.open(root/'data/masks'/(k+'.png')))>0
        pred=np.asarray(Image.open(run/'predictions'/(k+'.png')))>0
        check(int((gt&pred).sum())==int(item['tp']) and int((pred&~gt).sum())==int(item['fp']) and int((~pred & gt).sum())==int(item['fn']),k)
        h,w=gt.shape
        if photo not in assets:
            im=ImageOps.exif_transpose(Image.open('phase2/photos/'+photo+'.jpg')).convert('RGB')
            assets[photo]=image64(im.resize((w,h),Image.Resampling.LANCZOS),'JPEG')
        overlay=np.zeros((h,w,4),dtype=np.uint8)
        overlay[pred & gt]=[58,218,145,105]
        overlay[pred & ~gt]=[255,110,72,168]
        overlay[gt & ~pred]=[71,168,255,174]
        overlay[edge(gt)]=[190,223,255,255]
        overlay[edge(pred)]=[255,236,126,255]
        info=details[k]
        cases.append(dict(**item,boundary_f1=float(info['boundary_f1']),offset_iou=float(info['offset_iou']),replay_pixels_different=int(info['replay_pixels_different']),photo=photo,tap=[int(r['tx']),int(r['ty'])],width=w,height=h,mask=image64(Image.fromarray(overlay),'PNG'),credit=r['credit']+' · '+r['license'],source=r['page']))
    data=json.dumps(dict(assets=assets,cases=cases,stats=read(run/'metrics.json'),extra=read(run/'diagnostics.json'))).replace('<',r'\u003c')
    template=(root/'src/validation.html').read_text(encoding='utf-8-sig')
    (root/'review/Validation.html').write_text(template.replace('__REPORT__',data),encoding='utf8')
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--photos',action='store_true',help='Retrieve the 49 reviewed photos and check their original hashes')
    ap.add_argument('--offline',action='store_true',help='Fetch, check and regenerate Phase 3 including the full offline reviewer')
    ap.add_argument('--reserve',action='store_true',help='Also fetch all 200 reserve records and rebuild the Phase 2 gallery')
    opts=ap.parse_args()
    verify()
    if not any(vars(opts).values()):return
    for folder in ['phase2/photos','phase2/queue','phase3/data/masks','phase3/guides']:
        Path(folder).mkdir(exist_ok=True,parents=True)
    ids={p['id'] for p in read('phase3/data/review.json')['photos']}
    items=[r for r in csv.DictReader(open('phase2/sources/downloads.csv',encoding='utf8')) if r['sha'] and (opts.reserve or r['id'] in ids)]
    check(len(items)==(249 if opts.reserve else 49),'Source catalogue mismatch')
    with ThreadPoolExecutor(3) as pool:list(pool.map(get_photo,items))
    print('Source hashes verified',len(items),flush=True)
    if opts.offline or opts.reserve:
        run('phase2','src/previews.py')
        if opts.reserve:run('phase2','src/build.py')
        run('phase3','src/prepare.py')
        run('phase3','src/assemble.py')
        validation()
        verify()
if __name__=='__main__':main()
