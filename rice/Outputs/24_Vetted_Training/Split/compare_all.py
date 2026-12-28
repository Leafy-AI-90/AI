"""Reconcile locked scores with the historical comparison, without training or tuning."""
from split import here, out, dec, ref, read, sha, np, json, csv, Counter
from math import isfinite, inf

root = here.parent
arms = ['Training','Training/Conservative','Edge','Shape','Context','Safe','Global','Deep','Regions']

def check_lock(path):
    meta=json.loads(path.read_bytes())
    for k,v in meta.get('sha256',meta).items():
        assert sha(path.parent/k)==v, (path,k)
    return meta

def indexed(rows,key='id'):
    records={r[key]:r for r in rows}
    assert len(records)==len(rows)
    return records

def refs(rows,model):
    if model=='Regions':
        rows=[dict(r,matched=r['seg_hit']) for r in rows]
    else:
        rows=[r for r in rows if r['model']==model]
    tab={(r['grid'],r['id'],r['region']):(int(r['area']),int(r['matched'])) for r in rows}
    assert len(tab)==len(rows)==459
    return tab

def check_ledger(arm, decisions, data):
    checks={'Safe':'fit','Global':'calibration','Deep':'fit_regions','Regions':'fit'}
    ledger=read(root/arm/(checks.get(arm,'replay')+'.csv'))
    negative=[r for r in ledger if r.get('label',r.get('target'))=='0']
    fit={i for i,r in data.items() if r['role']=='train'}
    assert {r['id'] for r in negative}==fit
    if arm in ('Global','Safe'):
        assert len(negative)==26
    else:
        assert len(negative)==46
        assert {(r['id'],r.get('region_id',r.get('region'))) for r in negative}=={
            (r['image_id'],k) for k,r in decisions.items() if r['image_id'] in fit and r['decision']=='approve_fp'}
    positive={r['id'] for r in ledger if r.get('label',r.get('target'))=='1'}
    assert positive.isdisjoint(data)
    if arm=='Safe':
        safe=read(root/'Safe/positive_check.csv')
        assert positive=={r['id'] for r in safe}
        assert Counter(r['role'] for r in safe)=={'dev':15,'fit':161}
        rgb={r['rgb_sha'] for r in read(ref/'controls.csv')+read(out/'20_Multileaf/Benchmark/held_controls.csv')}
        assert all(r['rgb_sha'] not in rgb for r in safe)
    else:
        assert positive<={r['id'] for r in read(here/'positive_checks.csv')}

def posthoc(data, flagged, screen, chosen):
    g=chosen['Global']
    eligible={i for i in flagged if g[i]['reason'] in ('retained','veto')}
    floor=min(float(g[i]['score']) for i in screen&eligible)
    strict={i for i in eligible if float(g[i]['score']) < .90*floor}
    joint={i for i in flagged if all(x[i]['reason']=='veto' for x in chosen.values())}
    assert strict=={'Healthy0555'}
    assert joint=={'Healthy0098','Healthy0122','Healthy0239','Healthy0313','Healthy0367','Healthy0555'}
    for arm,removed in [('Global_calibrated',strict),('Consensus',joint)]:
        print('Post hoc from locked predictions',arm,sorted(removed))
        path=root/arm/'photos.csv'
        check_lock(path.parent/'scored.json')
        if arm=='Global_calibrated':
            assert check_lock(path.parent/'calibrated.json')['threshold']==.90*floor
        saved=indexed(read(path))
        assert saved.keys()==data.keys()
        key='vetted' if 'vetted' in next(iter(saved.values())) else 'consensus'
        for i,r in saved.items():
            assert all(r[k]==v for k,v in data[i].items())
            assert int(r[key])==int(i in flagged-removed)
        for n in (128,512):
            with np.load(ref/f'Masks/joint_veto_{n}.npz') as base,np.load(path.parent/f'Masks/{key}_{n}.npz') as new:
                assert np.array_equal(new['ids'],base['ids']) and np.array_equal(new['pred'],base['pred'])
        assert refs(read(path.parent/'targets.csv'),key)==refs(read(ref/'targets.csv'),'joint_veto')
        print('Exact post-hoc replay match',arm)

def main():
    if not __debug__: raise RuntimeError('Use Python without -O')
    check_lock(dec/'verification.json')
    old=json.loads((ref/'control.json').read_bytes())
    assert sha(ref/'controls.csv')==old['identities']
    selected=out/'17_Multiscale/selected.json'
    assert sha(selected)==old['default'] and json.loads(selected.read_bytes())==dict(model='A',mode='filtered')
    data=indexed(read(here/'eval.csv'))
    previous=indexed(read(ref/'controls.csv')+read(ref/'archive_photos.csv'))
    assert len(data)==970 and data.keys()==previous.keys()
    for i,r in data.items():
        assert all(r[k]==previous[i][k] for k in ('group','label','flag'))
    flagged={i for i,r in data.items() if r['flag']=='1'}
    reserved={i for i,r in data.items() if r['role']=='audit' and r['verdict']=='approve_fp'}
    protected={i for i,r in data.items() if r['verdict'] in ('hold','mixed','reject_fp')}
    blasts={i for i,r in data.items() if r['label']=='Blast'}
    screen={i for i,r in data.items() if r['role']=='blast'}
    assert len(protected)==70 and len(reserved)==11 and len(screen)==474 and len(screen&flagged)==451
    assert (protected|reserved)<=flagged
    decisions=indexed(read(dec/'regions.csv'),'region_id')
    review=indexed(read(root/'Reannotation/regions.csv'),'region_id')
    assert len(review)==92 and set(review)=={k for k,r in decisions.items() if r['decision']!='approve_fp'}
    assert all(all(r[f]==decisions[k][f] for f in ('image_id','decision','mask_sha256')) for k,r in review.items())
    reference=refs(read(ref/'targets.csv'),'joint_veto')
    bench=[i for i,r in data.items() if r['role']=='benchmark']
    assert len(bench)==48
    base_masks={}
    for n in (128,512):
        with np.load(ref/f'Masks/joint_veto_{n}.npz') as z:
            assert list(z['ids'])==bench
            base_masks[n]=z['pred']
    rows=[]
    losses={}
    chosen={}
    for arm in ['joint_veto']+arms:
        region=arm=='Regions'
        baseline=arm=='joint_veto'
        fallback=arm=='Training/Conservative'
        folder=root/arm
        cutoff=''
        bound=''
        feasible=set()
        limit=set()
        kept=set(decisions)
        current=reference
        if baseline:
            alive=flagged
        else:
            if fallback:
                assert sha(root/'Training/fallback.md')=='a32944967142f26bbd1403001ffc2aef165126dc06d6ce144b83383613adcca0'
                cutoff=.10
            else:
                check_ledger(arm,decisions,data)
                lock=check_lock(folder/'locked.json')
                check_lock(folder/'scored.json')
                if arm=='Edge':lock=check_lock(folder/'photo_lock.json')
                cutoff=lock.get('threshold',lock.get('cutoff'))
                assert cutoff is not None
            photos=indexed(read(folder/'photos.csv'))
            assert photos.keys()==data.keys()
            if arm in ('Training','Global','Deep'):chosen[arm]=photos
            for i,q in photos.items():
                assert all(q[k]==v for k,v in data[i].items()),(arm,i)
            col='alert' if region else 'vetted'
            assert all(q[col] in ('0','1') for q in photos.values())
            alive={i for i,r in photos.items() if r[col]=='1'}
            assert alive<=flagged
            veto=flagged-alive
            scores={}
            if region:
                assert alive==flagged
                rg=read(folder/'regions.csv')
                before=Counter(r['id'] for r in rg)
                after=Counter(r['id'] for r in rg if r['keep']=='1')
                assert all((int(r['before']),int(r['after']))==(before[i],after[i]) and (after[i]>0)==(i in alive) for i,r in photos.items())
                checked=indexed([r for r in rg if r['decision']],'region_id')
                kept={k for k,q in checked.items() if q['keep']=='1'}
                current=refs(read(folder/'targets.csv'),arm)
                assert current==reference
            else:
                for i,r in photos.items():
                    assert r['joint_veto']==data[i]['flag'] and (r['reason']=='veto')==(i in veto)
                    if i in veto:
                        scores[i]=float(r['score'])
                        assert isfinite(scores[i]) and scores[i]<cutoff
                    if r['reason']=='retained':assert float(r['score'])>=cutoff
                assert set(indexed(read(folder/'changes.csv')))==veto
                if arm=='Training':primary=photos
                if fallback:
                    for i,p in primary.items():
                        assert p['score']==photos[i]['score']
                        assert (i in veto)==(p['reason']=='veto' and float(p['score'])<cutoff)
                    assert not veto.intersection(bench)
                # All photo vetoes use score < cutoff. A tie with the first protected
                # veto must be excluded. Guarded cases cannot start firing on tightening.
                blockers=veto&(protected|blasts)
                first=min((scores[i] for i in blockers),default=inf)
                feasible={i for i in reserved&veto if scores[i]<first}
                limit={i for i in blockers if scores[i]==first}
                bound=len(feasible)
                p=root/'Training' if fallback else folder
                checked=indexed(read(p/'regions.csv'),'region_id')
                if not fallback:
                    assert all(int(q['cleared'])==int(q['id'] in veto) for q in checked.values())
                kept={k for k,r in checked.items() if r['id'] in alive}
                target=read(p/'targets.csv')
                current=refs(target,'vetted')
                assert refs(target,'joint_veto')==reference
                assert current=={k:(a,0 if k[1] in veto else h) for k,(a,h) in reference.items()}
                for n,m in base_masks.items():
                    for name in ('joint_veto','vetted'):
                        keep=np.array([name=='joint_veto' or i not in veto for i in bench])[:,None,None]
                        with np.load(p/f'Masks/{name}_{n}.npz') as z:
                            assert list(z['ids'])==bench and np.array_equal(z['pred'],m&keep)
            assert checked.keys()==decisions.keys()
            for k,r in checked.items():
                q=decisions[k]
                assert r['id']==q['image_id'] and r['decision']==q['decision'] and r['role']==data[r['id']]['role']
        lost=flagged-alive
        if not baseline: losses[folder.name]=lost&screen
        def count(**attrs):
            return sum(all(data[i][k]==v for k,v in attrs.items()) for i in alive)
        item=dict(arm=arm,unit='trigger' if region else 'photo',cutoff=cutoff,
                  reserved_no_lesion_11=len(reserved&alive),reserved_cleared=len(reserved-alive),
                  blast_474=len(screen&alive),blast_lost=len(lost&screen),
                  possible_40=count(verdict='reject_fp'),mixed_26=count(verdict='mixed'),unsure_4=count(verdict='hold'),
                  protected_lost_70=len(lost&protected),train_26=count(role='train'),
                  historical_healthy_contaminated_420=count(group='screen',label='Healthy'),
                  previously_quiet_312=count(role='quiet'),archive_blast_17=count(group='archive',label='Blast'),
                  archive_healthy_11=count(group='archive',label='Healthy'),benchmark_blast_30=count(group='benchmark',label='Blast'),
                  benchmark_brown_18=count(group='benchmark',label='Brownspot'))
        for n in (128,512):
            for band,test in [('tiny',lambda a:a<=4*(n//128)**2),('small',lambda a:a<32*(n//128)**2),('larger',lambda a:a>=32*(n//128)**2)]:
                hits={k for k,(area,h) in current.items() if k[0]==str(n) and test(area)}
                item[f'{band}_{n}_of_{len(hits)}']=sum(current[k][1] for k in hits)
                item[f'lost_{band}_{n}']=sum(reference[k][1]>current[k][1] for k in hits)
        for v,name in [('approve_fp','no_lesion'),('reject_fp','possible'),('hold','unsure')]:
            sub={k for k,r in decisions.items() if r['decision']==v and data[r['image_id']]['role']=='audit'}
            item[f'audit_{name}_triggers_retained_{len(sub)}']=len(kept&sub)
        item.update(tightening_upper_bound_of_11=bound,strictly_before_first_protected='|'.join(sorted(feasible)),
                    first_protected_veto_ids='|'.join(sorted(limit)),lost_blast_ids='|'.join(sorted(lost&screen)),
                    lost_protected_ids='|'.join(sorted(lost&protected)),cleared_audit_no_lesion_ids='|'.join(sorted(lost&reserved)))
        rows.append(item)
        print(arm,list(item.values())[:16],bound,sorted(limit))
    posthoc(data,flagged,screen,chosen)
    blast=indexed(read(root/'Blast_Check/photos.csv'),'image_id')
    regions=indexed(read(root/'Blast_Check/regions.csv'),'region_id')
    assert set(blast)==set.union(*losses.values())
    for arm in arms[:-1]:
        name=arm.split('/')[-1]
        assert {i for i,r in blast.items() if int(r['lost_'+name])}==losses[name]
    assert Counter(r['image_id'] for r in regions.values())=={i:int(r['regions']) for i,r in blast.items()}
    print('Blast review',len(blast),len(regions))
    with (root/'comparison.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':main()
