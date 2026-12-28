"""Exercise complete raw-image inference on every post hoc change, plus a retained disagreement."""
from consensus import *
def main():
    ledgers={name:read(ROOT/name/'photos.csv') for name in LOCKS}
    candidates=[]
    for rr in zip(*ledgers.values(),strict=True):
        assert len({r['id'] for r in rr})==1
        r=rr[0]
        if r['label']!='Healthy' or r['group']!='screen' or r['joint_veto']!='1':continue
        count=sum(q['reason']=='veto' for q in rr)
        if count==3 or (count==2 and not any(q[0]==2 for q in candidates)):candidates.append((count,r,rr))
    images={r['image_id']:r for r in read(ROOT/'Decisions/regions.csv')}
    state=load()
    folder=HERE/'Live'
    folder.mkdir(exist_ok=True)
    reports=[]
    for count,r,rr in candidates:
        uid=r['id']
        rec=images[uid]
        src=OUT/'22_FP_Review'/rec['image']
        assert sha(src)==rec['image_sha256']
        masks,info=predict(s.read_rgb(src),state)
        assert info['joint_veto'] and info['alert']==(count!=3)
        for name,q in zip(LOCKS,rr,strict=True):
            vote=info['votes'][name]
            assert vote['reason']==q['reason']
            if q['score']:assert abs(max(vote['scores'])-float(q['score']))<1e-4
        d=dict(id=uid,role=r['role'],verdict=r['verdict'],vetoes=count,alert=int(info['alert']),image_sha256=rec['image_sha256'])
        for n,m in masks.items():
            p=folder/f'{uid}_{n}.png'
            Image.fromarray(m.astype('uint8')*255).save(p)
            assert np.array_equal(np.asarray(Image.open(p))>0,m)
            d[f'pixels_{n}']=int(m.sum())
            d[f'sha_{n}']=sha(p)
            if count==3:assert not m.any()
        d['votes']=json.dumps(info['votes'])
        reports.append(d)
        print(uid,count,d['pixels_128'],d['pixels_512'])
    save(HERE/'live.csv',reports)
if __name__=='__main__':main()
