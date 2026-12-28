"""Read a review export without altering the drafts, decisions or datasets."""
from build import *
def verify(review):
    draft=json.loads((OUT/'drafts.json').read_text(encoding='utf8'))
    assert review['version']==draft['version'] and review['schema']==2
    counts=Counter()
    assert len(review['photos'])==len(draft['photos'])
    for r,p in zip(review['photos'],draft['photos']):
        assert r['id']==p['id'] and r['sha']==p['sha']
        assert hashlib.sha256(Path('photos',p['id']+'.jpg').read_bytes()).hexdigest()==p['sha']
        w,h=r['width'],r['height']
        assert (w,h)==(p['w'],p['h']) and len(p['leaves'])<=len(r['leaves'])<=150
        shapes=[];occupied=np.zeros((h,w),bool)
        for j,l in enumerate(r['leaves'],1):
            assert l['id']==j and l['state'] in ('pending','reject','flag','accept') and isinstance(l['memo'],str)
            shape,m=check(l,w,h)
            if l['state']=='accept':
                assert all(shape.disjoint(a) for a in shapes) and not (occupied&m).any(),(p['id'],j,'overlapping accepted leaves')
                shapes.append(shape);occupied|=m
            counts[l['state']]+=1
    return counts
if __name__=='__main__':
    if not __debug__:sys.exit('Run with assertions enabled.')
    if sys.argv[1:]==['--test']:
        d=json.loads((OUT/'drafts.json').read_text(encoding='utf8'))
        example=dict(version=d['version'],schema=2,photos=[dict(id=p['id'],sha=p['sha'],width=p['w'],height=p['h'],leaves=[dict(id=i,state='accept',memo='',xy=l['xy'],tap=l['tap']) for i,l in enumerate(p['leaves'],1)]) for p in d['photos']])
        print('In-memory overlap and integrity test only',sum(verify(example).values()))
    else:print(verify(json.loads(Path(sys.argv[1]).read_text(encoding='utf-8-sig'))))
