"""Benchmark locked weights and thresholds without using review data as runtime guards."""
from fit import *


def main():
    lock=json.loads((H/'locked.json').read_text())
    for p,digest in lock['inputs'].items():
        assert sha(O/p)==digest,p
    trial=read(H/'validation.csv')
    controls={r['id']:r for r in read(O/'20_Multileaf/Benchmark/controls.csv') if r['group']=='screen'}
    roles,_=targets()
    assert controls.keys()==roles.keys() and len(roles)==894
    assert all(r['flag']==controls[i]['joint_veto'] for i,r in roles.items())
    expected={r['region_id']:int(r['area']) for r in read(D/'Regions/regions.csv') if r['group']=='screen'}
    with np.load(C/'alerts.npz') as d:
        ids=d['ids'].tolist()
        assert len(ids)==559 and set(ids)=={uid for uid,r in roles.items() if r['flag']=='1'}
        regions=[]
        for uid,rgb,lm in zip(ids,d['rgb'],d['labelmap'],strict=True):
            for k in range(1,lm.max()+1):
                rid=f'{uid}-R{k:02}'
                m=lm==k
                assert int(m.sum())==expected.pop(rid)
                regions.append((uid,rid,features(*view(rgb,m))))
    assert not expected
    x=np.stack([r[2] for r in regions])
    assert np.isfinite(x).all()
    lookup=defaultdict(list)
    for j,(uid,rid,f) in enumerate(regions):
        lookup[uid].append(j)
    metadata={r['image_id']:r for r in read(I/'photos.csv')}
    decisions={r['case_id']:r['action'] for r in read(I/'cases.csv') if r['group']=='regions'}
    fitrows=read(H/'training.csv')
    original={r['id'] for r in fitrows if r['pool']=='original'}
    extra={r['id'] for r in fitrows if r['pool']=='review'}
    positive={uid for uid,r in metadata.items() if int(r['positive_pixels'])}
    unsure={uid for uid,r in metadata.items() if int(r['unresolved_cases'])}
    blast={uid for uid,r in roles.items() if r['label']=='Blast'}
    healthy=set(roles)-blast
    must_keep=positive|unsure|blast
    reserved={uid for uid,r in roles.items() if r['role']=='audit' and r['verdict']=='approve_fp'}
    protected={uid for uid in ids if uid in healthy and roles[uid]['verdict']!='approve_fp'}
    reviewed={uid for uid in healthy if uid in ids and uid not in must_keep}
    assert len(reserved)==11 and len(protected)==70
    with np.load(H/'models.npz') as models:
        preds={k:predict(models[k],x) for k in models.files}
    report=[]; detail=[]; photo=[]
    for arm in ARMS:
        fitted=original if arm=='original' else original|extra
        selected={int(r['epoch']) for r in trial if r['arm']==arm and int(r['selected'])}
        assert len(selected)==1
        for epoch in CHECKPOINTS:
            active=[r for r in trial if r['arm']==arm and int(r['epoch'])==epoch]
            scores=np.stack([preds[f"{arm}_{r['seed']}_{epoch}"] for r in active],axis=1)
            thresholds=np.array([float(r['threshold']) for r in active])
            reject=scores<thresholds
            for seed,drop in zip([*SEEDS,'all'],[*reject.T,reject.all(1)],strict=True):
                veto={uid for uid in ids if drop[lookup[uid]].all()}
                rejected={regions[j][1] for j in np.where(drop)[0]}
                report.append(dict(arm=arm,epoch=epoch,selected=int(epoch in selected),seed=seed,
                    healthy_alerts=108-len(veto&healthy),blast_alerts=451-len(veto&blast),
                    audit11_cleared=len(veto&reserved),protected70_lost=len(veto&protected),
                    healthy_positive_lost=len(veto&positive&healthy),healthy_unresolved_lost=len(veto&unsure&healthy),
                    reviewed_negative_nonfit_cleared=len((veto&reviewed)-fitted),
                    reviewed_negative_fit_cleared=len(veto&reviewed&fitted),
                    quiet_new=0,regional_low_scores=len(rejected),
                    low_scores_accepted=sum(decisions.get(r)=='positive' for r in rejected),
                    low_scores_unresolved=sum(decisions.get(r)=='ignore' for r in rejected),
                    suppressed_regions=sum(len(lookup[i]) for i in veto),
                    veto_ids='|'.join(sorted(veto))))
                if seed!='all' or epoch not in selected: continue
                print(report[-1])
                for uid,r in roles.items():
                    photo.append(dict(arm=arm,id=uid,label=r['label'],role=r['role'],group_id=r['group_id'],
                        fit=int(uid in fitted),accepted=int(uid in positive),unresolved=int(uid in unsure),
                        previous_verdict=r['verdict'],joint_veto=int(r['flag']),prediction=int(r['flag'])-int(uid in veto),
                        veto=int(uid in veto),regions=len(lookup[uid]),
                        margin=max((float((scores[j]-thresholds).max()) for j in lookup[uid]),default='')))
                for j,(uid,rid,_) in enumerate(regions):
                    detail.append(dict(arm=arm,id=uid,region_id=rid,photo_veto=int(uid in veto),
                        score_low_all=int(drop[j]),review_action=decisions.get(rid,''),
                        **{f'score_{s}':scores[j,k] for k,s in enumerate(SEEDS)}))
    write('screen.csv',report)
    write('regions.csv',detail)
    write('photos.csv',photo)
    write('changes.csv',[r for r in photo if r['veto']] or [{k:'' for k in photo[0]}])
    save('scored.json',dict(benchmark='Joint_veto',historical_screen=len(roles),flagged=len(ids),
        accepted_or_unresolved_healthy=len((positive|unsure)&healthy),
        all_reviewed_triggers_negative=len(reviewed),regions=len(regions),
        sha256={p.relative_to(O).as_posix():sha(p) for p in [C/'alerts.npz',H/'score.py',H/'locked.json',
            H/'screen.csv',H/'regions.csv',H/'photos.csv',H/'changes.csv']}))


if __name__=='__main__':
    main()

