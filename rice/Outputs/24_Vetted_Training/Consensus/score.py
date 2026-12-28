"""Post hoc development only. Verify each locked report, join paired outcomes and rescore benchmark masks."""
from consensus import *
import control21 as old
joint='joint_veto'
def save(path,rows,cols=None):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols or list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def compare():
    load()
    inputs={}
    ledgers=[]
    regsets=[]
    for name,key in LOCKS.items():
        d=ROOT/name
        for manifest in ('locked.json','scored.json'):
            for path,h in json.loads((d/manifest).read_text())['sha256'].items():
                assert sha(d/path)==h,path
            inputs[name+'/'+manifest]=sha(d/manifest)
        ledgers.append(read(d/'photos.csv'))
        regsets.append(read(d/'regions.csv'))
    split={r['id']:r for r in read(ROOT/'Split/eval.csv')}
    rows={}
    for records in zip(*ledgers,strict=True):
        r=records[0]
        uid=r['id']
        prior=int(r[joint])
        for q in records:
            assert all(q[k]==v for k,v in split[uid].items())
            assert q[joint]==r['flag'] and q['A_filtered']==r['A_filtered']
            assert int(q['vetted'])==prior-int(q['reason']=='veto')
        reasons={k:q['reason'] for k,q in zip(LOCKS,records,strict=True)}
        veto=unanimous(reasons)
        assert uid not in rows
        rows[uid]=dict(**split[uid],A_filtered=int(r['A_filtered']),joint_veto=prior,consensus=prior-int(veto),
            reason='veto' if veto else 'retained' if prior else 'inactive',**reasons)
    assert set(rows)==set(split) and len(rows)==970
    photos=list(rows.values())
    changes=[q for q in photos if q['reason']=='veto']
    save(HERE/'photos.csv',photos)
    save(HERE/'changes.csv',changes)
    reviewed={r['region_id']:r for r in read(ROOT/'Decisions/regions.csv')}
    regions=[]
    for records in zip(*regsets,strict=True):
        r=records[0]
        rid=r['region_id']
        src=reviewed[rid]
        photo=rows[r['id']]
        assert src['decision']==r['decision'] and src['image_id']==r['id']
        assert sha(OUT/'22_FP_Review'/src['mask'])==src['mask_sha256']
        for k,q in zip(LOCKS,records,strict=True):
            assert all(r[t]==q[t] for t in ('id','role','region_id','decision'))
            assert int(q['cleared'])==int(photo[k]=='veto')
        regions.append(dict(id=r['id'],region_id=rid,decision=r['decision'],role=r['role'],area=src['area'],category=src['category'],
                 cleared=int(photo['reason']=='veto'),**{k:q['score'] for k,q in zip(LOCKS,records,strict=True)}))
    assert len(regions)==194 and set(reviewed)=={r['region_id'] for r in regions}
    save(HERE/'regions.csv',regions)
    save(HERE/'cleared_regions.csv',[r for r in regions if r['cleared']])
    groups=[]
    def group(name,filter_fn):
        rr=list(filter(filter_fn,photos))
        lost=[q['id'] for q in rr if q['reason']=='veto']
        groups.append(dict(subset=name,n=len(rr),**{k:sum(q[k] for q in rr) for k in ('A_filtered',joint,'consensus')},cleared=len(lost),cleared_ids='|'.join(lost)))
        print(groups[-1])
    group('historical_healthy',lambda q:q['group']=='screen' and q['label']=='Healthy')
    group('screen_blast',lambda q:q['role']=='blast')
    for role in ('audit','train','excluded'):
        group(role+'_unanimous',lambda q:q['role']==role and q['verdict']=='approve_fp')
    group('protected',lambda q:q['verdict'] in ('mixed','reject_fp','hold'))
    for verdict in ('mixed','reject_fp','hold'):
        group(verdict,lambda q:q['verdict']==verdict)
    for g in ('benchmark','archive'):
        for lab in sorted({q['label'] for q in photos if q['group']==g}):
            group(g+'_'+lab,lambda q:q['group']==g and q['label']==lab)
    save(HERE/'summary.csv',groups)
    live=read(HERE/'live.csv')
    assert {q['id'] for q in changes}=={q['id'] for q in live if q['alert']=='0'}
    for q in live:
        assert int(q['alert'])==rows[q['id']]['consensus']
        for n in [128,512]:assert sha(HERE/f"Live/{q['id']}_{n}.png")==q[f'sha_{n}']
    masks(photos)
    files=['score.py','consensus.py','live.py','run.ps1','live.csv','photos.csv','changes.csv','regions.csv','cleared_regions.csv','summary.csv','retention.csv','metrics.csv','targets.csv']
    report=dict(status='Rejected. Post hoc development only. Models chosen after their individual outcomes were known.',inputs=inputs,sha256={p:sha(HERE/p) for p in files})
    (HERE/'scored.json').write_text(json.dumps(report,indent=2))

def masks(photos):
    dest=HERE/'Masks'
    dest.mkdir(exist_ok=True)
    pairs=[q for q in photos if q['group']=='benchmark']
    for n in (128,512):
        ids,base=old.load_mask(joint,n)
        assert ids==[r['id'] for r in pairs]
        keep=np.array([q['reason']!='veto' for q in pairs])[:,None,None]
        pred=base&keep
        if n==128:assert all(s.flag(x)==r['consensus'] for x,r in zip(pred,pairs,strict=True))
        for name,mask in ((joint,base),('consensus',pred)):
            np.savez_compressed(dest/f'{name}_{n}.npz',ids=ids,pred=mask)
    e=s.e
    e.here=HERE
    e.names=[joint,'consensus']
    e.baseline=joint
    e.savecsv=lambda path,rows:save(path,rows,None if rows else ['model','grid','id','region','area','small','tiny','matched','touches','covered','best_iou','previous','change','prior_touches','split_change','prior_covered'])
    e.metrics()
    targets=read(HERE/'targets.csv')
    former=read(old.dest/'metrics.csv')
    metrics=read(HERE/'metrics.csv')
    retention=[]
    for n in ('128','512'):
        get=lambda records:next(q for q in records if q['model']==joint and q['grid']==n)
        assert all(get(metrics)[k]==get(former)[k] for k in ('tp','fp','fn','matched','small','tiny','edge_f1','pooled_iou'))
        for band in ('all','small','tiny','larger'):
            rr=[q for q in targets if q['model']=='consensus' and q['grid']==n and (band=='all' or q.get(band)=='1' or band=='larger' and q['small']=='0')]
            retention.append(dict(grid=n,band=band,total=len(rr),prior=sum(int(r['previous']) for r in rr),current=sum(int(r['matched']) for r in rr),lost=sum(int(r['change'])<0 for r in rr),gained=sum(int(r['change'])>0 for r in rr)))
    save(HERE/'retention.csv',retention)
if __name__=='__main__':compare()

