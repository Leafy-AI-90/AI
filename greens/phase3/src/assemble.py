"""Combine manually traced annotations. All new decisions start pending."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path('../phase2/src').resolve()))
from build import check,save,b64,Counter,Image,ImageOps,json,hashlib,np
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check_one(m,leaves,only_accepted=False):
    k=m['id'];w,h=m['w'],m['h']
    old=[(l,*check(l,w,h)) for l in m['locked']]
    active=[]
    for i,l in enumerate(leaves):
        try:s,b=check(l,w,h)
        except Exception as e:raise ValueError((k,i+1,'invalid shape')) from e
        orig=m['leaves'][i] if i<len(m['leaves']) else {}
        if only_accepted:
            assert l['id']==i+1 and l['state'] in ['pending','flag','reject','accept'] and isinstance(l['memo'],str)
            if l['state']!='accept':continue
        else:assert l['confidence'] in ['high','medium','low'] and l['note']
        for t,a,c in old+active:
            if orig.get('revision') and t.get('state')=='flag' and t['id']==orig['revision']:continue
            if not s.disjoint(a) or (c&b).any():
                raise ValueError((k,i+1,'overlap',t.get('id'),int((c&b).sum())))
        active.append((dict(id='new '+str(i+1)),s,b))
    return active
def export_check(file):
    d=read('review/drafts.json');r=read(file)
    assert r['version']==d['version'] and r['parent']==d['parent'] and r['schema']==3
    states=Counter()
    for a,b in zip(r['photos'],d['photos'],strict=True):
        assert a['id']==b['id'] and a['sha']==b['sha'] and a['width']==b['w'] and a['height']==b['h']
        assert len(b['leaves'])<=len(a['leaves'])<=150
        check_one(b,a['leaves'],True)
        states.update(l['state'] for l in a['leaves'])
    print(states)
def main(sample=False):
    base=read('../phase2/review/drafts.json');original=read('data/review.json')
    assert original['version']==base['version']
    parent=sha('data/review.json')
    assert parent=='9cafbf4a86d40ae537860cacbffda37eac96323dcd3818117334ebc05980b45e'
    batch={};photos=[];audit=[];geometry=[];counts=Counter()
    for team in 'ABC':
        path=Path('annotations/'+team+'.json')
        if not path.exists() and sample:continue
        for p in read(path):
            assert p['id'] not in batch
            batch[p['id']]=(team,p)
    if not sample:assert set(batch)=={m['id'] for m in base['photos']}
    rev=read('annotations/revision.json')[0]
    held=read('annotations/holds.json')
    for m,o in zip(base['photos'],original['photos'],strict=True):
        k=m['id'];assert k==o['id']
        team,p=batch.get(k,('',dict(note='',leaves=[])))
        fresh=[dict(l,original=i) for i,l in enumerate(p['leaves'],1) if k+'_'+str(i) not in held]
        assert not any(l.get('revision') for l in fresh)
        proposed=[*fresh]
        if k==rev['id']:proposed=rev['leaves']+proposed
        audit.append(dict(photo=k,batch=team,new=len(fresh),revision=len(proposed)-len(fresh),previous=len(o['leaves']),held=len(p['leaves'])-len(fresh),group=m['group'],note=p['note']))
        if not proposed:continue
        m.update(leaves=proposed,locked=o['leaves'],batch=team,note=p['note'])
        for i,((_,shape,b),l) in enumerate(zip(check_one(m,proposed),proposed),1):
            counts[l['confidence']]+=1
            geometry.append(dict(photo=k,leaf=i,original=l.get('original','revision'),vertices=len(l['xy']),pixels=int(b.sum()),confidence=l['confidence'],review='pending'))
        photos.append(m)
    photos.sort(key=lambda m:(m['id']!=rev['id'],m['group'],m['id']))
    version=hashlib.sha256(json.dumps(photos,sort_keys=True).encode()).hexdigest()[:12]
    data=dict(version=version,parent=parent,photos=photos)
    stats=dict(version=version,inspected=len(batch),with_new=sum(bool(a['new']) for a in audit),gallery_photos=len(photos),new=sum(a['new'] for a in audit),revision=1,held=sum(a['held'] for a in audit),pending=len(geometry),confidence=counts)
    assert len(held)==stats['held']
    print(stats,flush=True)
    if sample:return
    def write(name,content):Path('review/'+name).write_text(json.dumps(content,ensure_ascii=False,indent=2),encoding='utf8')
    save('review/coverage.csv',audit);save('review/geometry.csv',geometry)
    write('drafts.json',data);write('summary.json',stats)
    for m in photos:
        path=Path('../phase2/photos/'+m['id']+'.jpg')
        assert sha(path)==m['sha']
        im=ImageOps.exif_transpose(Image.open(path)).convert('RGB')
        m.update(src=b64(im,1440),thumb=b64(im,108))
    template=Path('src/review.html').read_text(encoding='utf-8-sig')
    Path('review/Review.html').write_text(template.replace('__DATA__',json.dumps(data,separators=(',',':')).replace('<',r'\u003c')),encoding='utf8')
if __name__=='__main__':
    if not __debug__:sys.exit('Checks require assertions')
    if len(sys.argv)==1:main()
    elif sys.argv[1]=='--sample':main(True)
    else:export_check(sys.argv[1])
