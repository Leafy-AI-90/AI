"""Verify photo cohorts, reviewed marks, held-out component identities and both grids."""
from overlap import *
from scipy import ndimage
from urllib.parse import quote

def verify():
    if not __debug__: raise RuntimeError('Run without -O')
    scorelock=json.loads((training/'scored.json').read_bytes())
    assert all(sha(training/k)==v for k,v in scorelock['sha256'].items())
    fitted=json.loads((training/'locked.json').read_bytes())
    assert all(sha(training/k)==v for k,v in fitted['sha256'].items())
    splitrows=read(here/'eval.csv')
    photos=read(training/'photos.csv')
    idx={r['id']:r for r in photos}
    assert len(idx)==len(photos)==len(splitrows)==970
    for r in splitrows:
        p=idx[r['id']]
        assert all(p[k]==v for k,v in r.items())
        assert p['joint_veto']==r['flag'] and p['vetted'] in ('0','1')
        assert int(p['vetted'])==int(p['joint_veto'])-int(p['reason']=='veto')
        assert (p['reason']=='inactive')==(p['joint_veto']=='0')
    masks=[]
    refrows=read(ref/'targets.csv')
    scored=read(training/'targets.csv')
    for n in [128,512]:
        def stack(folder,name):
            with np.load(folder/'Masks'/f'{name}_{n}.npz') as z:
                assert list(z['ids'])==[r['id'] for r in splitrows if r['role']=='benchmark']
                assert z['pred'].shape==(48,n,n)
                return dict(zip(z['ids'],z['pred'],strict=True))
        old=stack(ref,'joint_veto')
        baseline=stack(training,'joint_veto')
        new=stack(training,'vetted')
        for i,a in old.items():
            assert np.array_equal(a,baseline[i])
            cleared=idx[i]['reason']=='veto'
            assert np.array_equal(new[i],a & (not cleared))
            if n==128:
                labels,c=ndimage.label(new[i],np.ones((3,3)))
                assert int(np.any(np.bincount(labels.ravel())[1:]>=8))==int(idx[i]['vetted'])
        def targets(rows,model):
            return {(r['id'],r['region']):(int(r['area']),int(r['matched'])) for r in rows if r['grid']==str(n) and r['model']==model}
        prior=targets(refrows,'joint_veto')
        current=targets(scored,'vetted')
        assert prior==targets(scored,'joint_veto')
        assert current=={k:(area,0 if idx[k[0]]['reason']=='veto' else hit) for k,(area,hit) in prior.items()}
        for band,pred in [('tiny',lambda a:a<=4*(n//128)**2),('small',lambda a:a<32*(n//128)**2),('larger',lambda a:a>=32*(n//128)**2)]:
            keys={k for k,(a,b) in prior.items() if pred(a)}
            before={k for k in keys if prior[k][1]}
            after={k for k in keys if current[k][1]}
            masks.append(dict(grid=n,band=band,targets=len(keys),baseline=len(before),vetted=len(after),
                              lost=len(before-after),gained=len(after-before),
                              lost_ids='|'.join(sorted('%s#%s'%k for k in before-after))))
    write('mask_check.csv',masks)
    regions=read(training/'regions.csv')
    checks={r['region_id']:r for r in read(dec/'regions.csv')}
    assert len(regions)==len(checks)==194 and {r['region_id'] for r in regions}==set(checks)
    scores=defaultdict(list)
    for r in regions:
        i=r['id']
        base=checks[r['region_id']]
        assert i==base['image_id'] and r['decision']==base['decision'] and r['role']==idx[i]['role']
        assert int(r['cleared'])==1-int(idx[i]['vetted'])
        scores[i].append(float(r['score']))
    assert len(scores)==108
    maps=out/'17_Multiscale/Maps'
    ids=json.loads((maps/'A_screen.json').read_bytes())['ids']
    assert ids==json.loads((maps/'context_screen.json').read_bytes())['ids']
    a,c=[np.load(maps/(name+'_screen.npy'),mmap_mode='r') for name in ('A','context')]
    for j,i in enumerate(ids):
        p=idx[i]
        if p['joint_veto']=='0':continue
        if i in scores:assert max(scores[i])==float(p['score'])
        clear=int(np.count_nonzero(a[j]>=.90)<=1024 and c[j].max()<.97 and float(p['score'])<fitted['threshold'])
        assert clear==1-int(p['vetted'])
    cohorts=[]
    def add(name,rows):
        b={r['id'] for r in rows if r['joint_veto']=='1'}
        y={r['id'] for r in rows if r['vetted']=='1'}
        cohorts.append(dict(cohort=name,photos=len(rows),groups=len({r['group_id'] for r in rows}),
                            baseline=len(b),vetted=len(y),cleared=len(b-y),added=len(y-b),
                            cleared_ids='|'.join(sorted(b-y))))
    healthy=[r for r in photos if r['group']=='screen' and r['label']=='Healthy']
    for k in ('audit','train','excluded'):
        rows=[p for p in healthy if p['role']==k]
        add(k,rows)
        for v in sorted({r['verdict'] for r in rows}):
            add(k+'_'+v,[r for r in rows if r['verdict']==v])
    add('previously_quiet',[p for p in healthy if p['role']=='quiet'])
    add('healthy_outside_fit_selection_biased',[p for p in healthy if p['role']!='train'])
    add('historical_healthy_contaminated',healthy)
    add('historical_rifat_contaminated',[p for p in photos if p['group']=='screen'])
    add('blast',[p for p in photos if p['role']=='blast'])
    for role in ['benchmark','archive']:
        for label in sorted({r['label'] for r in photos if r['role']==role}):
            add(role+'_'+label,[p for p in photos if p['role']==role and p['label']==label])
    write('cohorts.csv',cohorts)
    residual=[]
    reviewed=[]
    for k in ('audit','excluded','train'):
        for v in ('approve_fp','hold','reject_fp'):
            allrows=[r for r in regions if r['role']==k and r['decision']==v]
            kept=[r for r in allrows if not int(r['cleared'])]
            reviewed.append(dict(role=k,decision=v,regions=len(allrows),kept=len(kept),cleared=len(allrows)-len(kept),
                                 kept_photos=len({r['id'] for r in kept})))
            if v!='approve_fp':continue
            for r in sorted(kept,key=lambda r:r['region_id']):
                p=idx[r['id']]
                q=checks[r['region_id']]
                image=(review/q['image']).resolve().relative_to(out).as_posix()
                residual.append(dict(role=k,photo_verdict=p['verdict'],image_id=r['id'],region_id=r['region_id'],
                    decision=v,category=q['category'],trigger_area_128=q['area'],region_score=r['score'],
                    max_photo_score=p['score'],photo_reason=p['reason'],sheet='../../22_FP_Review/'+q['sheet'],
                    mask='../../22_FP_Review/'+q['mask'],image='../../'+image))
    write('reviewed_counts.csv',reviewed)
    write('residual_approved.csv',residual)
    lines=['# Approved false alarms on photos still alerting','',
           'The verifier keeps or clears an entire photo. Rows identify original 128-grid triggers on photos that still alert at the primary cutoff. They do not identify final 512-grid outlines. On mixed photos, other marks may warrant an alert. These approved regions already have a decision.','',
           '[CSV with scores and paths](residual_approved.csv) · [Possible lesions and unsure cases](../Reannotation/)','']
    for k,title in [('audit','Reserved audit'),('excluded','Excluded from fitting'),('train','Training diagnostics')]:
        sub=[r for r in residual if r['role']==k]
        lines+=['## '+title,'',f"{len(sub)} regions on {len({r['image_id'] for r in sub})} photos.",'',
                '| Region sheet | Photo verdict | Category | Trigger score | Photo score | Reason | Files |','|---|---|---|---:|---:|---|---|']
        for r in sub:
            for key in ['mask','image','sheet']: assert (here/r[key]).is_file()
            lines.append(f"| [{r['region_id']}]({quote(r['sheet'])}) | {r['photo_verdict']} | {r['category']} | {float(r['region_score']):.3f} | {float(r['max_photo_score']):.3f} | {r['photo_reason']} | [Image]({quote(r['image'])}) · [Mask]({quote(r['mask'])}) |")
        lines+=['']
    (here/'residual_approved.md').write_text('\n'.join(lines),encoding='utf8')
    print('Photo and region records verified',len(idx),len(regions))
    print('Residual reviewed negatives',len(residual),'on',len({r['image_id'] for r in residual}),'photos')
    print('Grids',masks)
    for r in cohorts: print(r['cohort'],r['photos'],r['baseline'],r['vetted'])
if __name__=='__main__': verify()
