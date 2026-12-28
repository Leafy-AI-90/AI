"""Score the fixed sparse pixel classifier on every prior Joint_veto screen alert."""
from native import *


def main():
    m,lock=load()
    roles,_=targets()
    cut=lock['region_cutoff']
    fitted={r['id'] for r in read(W/'pixels.csv')}
    control={r['id']:r['joint_veto'] for r in read(O/'20_Multileaf/Benchmark/controls.csv') if r['group']=='screen'}
    assert len(control)==894 and all(control[u]==r['flag'] for u,r in roles.items())
    rec=[]; scores=defaultdict(list)
    with np.load(C/'alerts.npz') as d:
        ids=d['ids'].tolist()
        assert set(ids)=={u for u,r in roles.items() if r['flag']=='1'} and len(ids)==559
        batch=[]; data=[]
        for j,(uid,lm) in enumerate(zip(ids,d['labelmap'],strict=True)):
            rgb=image(uid)
            h,w=rgb.shape[:2]
            projected=upscale(lm,(h,w))
            for k,(sy,sx) in enumerate(nd.find_objects(lm),1):
                top=max(0,int(sy.start*h/128)-1)
                bottom=min(h,int(sy.stop*h/128)+2)
                left=max(0,int(sx.start*w/128)-1)
                right=min(w,int(sx.stop*w/128)+2)
                y,x=np.where(projected[top:bottom,left:right]==k)
                sample=choose((y+top)*w+(x+left))
                assert len(sample)
                data.append(samples(rgb,sample))
                batch.append((uid,f'{uid}-R{k:02}',len(sample)))
            if len(batch)>=100 or j==len(ids)-1:
                for (u,rid,n),p in zip(batch,support(m,data),strict=True):
                    rec.append(dict(id=u,region_id=rid,sampled=n,score=p,below_threshold=int(p<cut)))
                    scores[u].append(p)
                batch.clear(); data.clear()
                print('photos',j+1,flush=True)
    assert len(rec)==sum(r['group']=='screen' for r in read(D/'Regions/regions.csv'))
    photos=[]
    for u,r in roles.items():
        flag=int(r['flag'])
        p=max(scores[u],default=None)
        veto=p is not None and p<cut
        review=PHOTOS.get(u,{})
        photos.append(dict(id=u,label=r['label'],role=r['role'],prior_verdict=r['verdict'],fit=int(u in fitted),
            positive=int(int(review.get('positive_pixels',0))>0),unresolved=int(int(review.get('unresolved_cases',0))>0),
            joint_veto=flag,prediction=flag-int(veto),score=p,veto=int(veto)))
    write(W/'photos.csv',photos)
    write(W/'regions.csv',rec)
    lost=[r for r in photos if r['veto']]
    oldneg=[r for r in lost if r['prior_verdict']=='approve_fp']
    summary=dict(healthy_alerts=sum(r['prediction'] for r in photos if r['label']=='Healthy'),
        blast_alerts=sum(r['prediction'] for r in photos if r['label']=='Blast'),
        blast_lost=[r['id'] for r in lost if r['label']=='Blast'],
        approved_negative_audit_cleared=[r['id'] for r in oldneg if r['role']=='audit'],
        original_protected70_lost=[r['id'] for r in lost if r['label']=='Healthy' and r['prior_verdict']!='approve_fp'],
        accepted_healthy_lost=[r['id'] for r in lost if r['positive'] and r['label']=='Healthy'],
        unresolved_healthy_lost=[r['id'] for r in lost if r['unresolved'] and r['label']=='Healthy'],
        no_lesion_cleared_nonfit=[r['id'] for r in lost if not r['positive'] and not r['unresolved'] and r['label']=='Healthy' and not r['fit']],
        quiet_new=0,sha256={p.relative_to(O).as_posix():sha(p) for p in [W/'benchmark.py',W/'photos.csv',W/'regions.csv',LOCK,C/'alerts.npz']})
    save(W/'summary.json',summary)
    print(summary)


if __name__=='__main__':
    main()

