"""Exploratory photo-only suppression check. No fitting or mask writes."""
import sys
from pathlib import Path
E=Path(__file__).resolve().parent
sys.path.insert(0,str(E.parent))
from native import *
sys.path[:0]=[str(O/'06_Code/core'),str(O/'11_Suppression/Engine')]
from data import ds
from glare import vetoes
from debris import reject
from candidates import policy

# Existing infer.filtered operations with no training or neural model import.
def filtered(o,c,im,side):
    base=policy.masks(o,o,c,side,['guard'])['guard']
    if vetoes(o,c,im)['bright_union']:
        return np.zeros_like(base),None
    return base & ~reject(im,base),None

B=O/'20_Multileaf/Benchmark'
M=B.parent/'Data'
R=D/'Regions'
F=O/'32_Review_Trial'


def external(controls):
    src=ds()
    bench=[r for r in src.rows if r['role'] in ('primary','challenge','external')]
    archive={r['id']:r for r in read(M/'manifest.csv') if r['split']!='train'}
    manifest=json.loads((R/'scored.json').read_text())
    for n in ['triggers.npz','regions.csv','photos.csv']:
        assert sha(R/n)==manifest[n]
    with np.load(R/'triggers.npz') as d:
        assert d['ids'].tolist()==[r['id'] for r in bench]
        masks=dict(zip(d['ids'].tolist(),d['before']))
    assert len(masks)==48 and len(archive)==28
    expected=defaultdict(list)
    for r in read(R/'regions.csv'):
        if r['group']!='screen':
            expected[r['id']].append(int(r['area']))
    paths={r['id']:r for r in bench}
    verified,lock=load()
    cut=lock['region_cutoff']
    records=[];regions=[]
    for uid,q in controls.items():
        if q['group']=='screen': continue
        if uid in paths:
            r=paths[uid]
            raw=src.read(r['photo'])
            assert hashlib.sha256(raw).hexdigest()==r['sha']
            src_sha=r['sha']
            with Image.open(io.BytesIO(raw)) as f:
                im=ImageOps.exif_transpose(f).convert('RGB')
            proposal=masks[uid]
            origin='before'
        else:
            a=archive[uid]
            file=M/a['path']
            cache=B/'Cache'/(uid+'.npz')
            assert sha(file)==a['sha256'] and sha(cache)==q['cache']
            src_sha=a['sha256']
            with Image.open(file) as f:
                im=ImageOps.exif_transpose(f).convert('RGB')
            with np.load(cache) as dat:
                proposal=filtered(dat['a'],dat['c'],im,128)[0] if q['joint_veto']=='1' else np.zeros((128,128),bool)
            origin='archive_cache'
        assert hashlib.sha256(im.tobytes()).hexdigest()==q['rgb_sha']
        lab,n=nd.label(proposal,CONN)
        area=np.bincount(lab.ravel())
        order=sorted((-int(area[k]),sy.start,sx.start,k) for k,(sy,sx) in enumerate(nd.find_objects(lab),1) if area[k]>=8)
        assert [(-a) for a,_,_,_ in order]==expected[uid]
        assert bool(order)==bool(int(q['joint_veto']))
        rgb=np.asarray(im)
        feats=[]; counts=[]
        for a,_,_,k in order:
            p=np.flatnonzero(upscale(lab==k,rgb.shape[:2]))
            chosen=choose(p)
            feats.append(samples(rgb,chosen))
            counts.append((len(chosen),len(p)))
        values=support(verified,feats) if feats else []
        for j,(value,details) in enumerate(zip(values,counts,strict=True),1):
            regions.append(dict(id=uid,region_id=f'{uid}-R{j:02}',area_128=expected[uid][j-1],
                native_pixels=details[1],sampled=details[0],score=value,below_threshold=int(value<cut)))
        score=max(values,default=None)
        # No proposal means pass through the original quiet decision.
        result=int(score is not None and score>=cut)
        records.append(dict(id=uid,group=q['group'],label=q['label'],base=int(q['joint_veto']),regions=len(order),
            support=score,threshold=cut,spatial=result,veto=int(q['joint_veto'])-result,source=origin,
            image_sha256=src_sha,rgb_sha256=q['rgb_sha'],archive_cache_sha256=q.get('cache','')))
    assert len(regions)==211 and len(records)==76 and sum(r['base'] for r in records)==49
    return records,regions


def combine(controls,ext):
    prior={r['id']:r for r in read(S/'eval.csv')}
    follow={r['id']:r for r in read(F/'followup_photos.csv')}
    finfo=json.loads((F/'followup.json').read_text())
    vfit=set(finfo['fit_ids'])
    sfit={r['id'] for r in read(W/'pixels.csv')}
    by_id={r['id']:r for r in read(W/'photos.csv')}
    ext={r['id']:r for r in ext}
    cutoff=json.loads(LOCK.read_text())['region_cutoff']
    assert len(controls)==970 and controls.keys()==prior.keys()==follow.keys()==set(by_id)|set(ext)
    assert sha(W/'photos.csv')==json.loads((W/'summary.json').read_text())['sha256'][(W/'photos.csv').relative_to(O).as_posix()]
    # Reconstruct updated healthy status from individual reviews independently.
    dec={r['case_id']:r['action'] for r in read(I/'cases.csv') if r['group']=='regions'}
    actions=defaultdict(set)
    for r in read(D/'Decisions/regions.csv'):
        if r['region_id'] not in dec: assert r['decision']=='approve_fp'
        actions[r['image_id']].add(dec.get(r['region_id'],'negative'))
    rows=[]
    for uid,q in controls.items():
        r=prior[uid]; v=follow[uid]
        assert v['label']==q['label']==r['label'] and v['group']==r['group']==q['group']
        assert v['base']==q['joint_veto']==r['flag']
        base=int(r['flag'])
        assert int(v['verified_fit'])==int(uid in vfit)
        if uid in by_id:
            b=by_id[uid]
            assert int(b['fit'])==int(uid in sfit) and b['joint_veto']==r['flag']
            p=float(b['score']) if b['score'] else None
            spatial=int(b['prediction'])
        else:
            p=ext[uid]['support'];spatial=ext[uid]['spatial']
        assert spatial==int(p is not None and p>=cutoff)<=base
        verified=int(v['verified'])
        assert verified==int(base and float(v['follow_score'])>=finfo['threshold'])
        if uid in actions:
            decision='possible' if 'positive' in actions[uid] else 'unresolved' if 'ignore' in actions[uid] else 'negative'
            assert v['status']==decision
        if r['role']=='audit': assert uid not in vfit|sfit
        agreement=base-int(base and spatial==0 and verified==0)
        assert agreement==max(spatial,verified)
        rows.append(dict(id=uid,group=q['group'],label=r['label'],role=r['role'],group_id=r['group_id'],
            original_verdict=r['verdict'],status=v['status'],spatial_fit=int(uid in sfit),verified_fit=int(uid in vfit),
            either_fit=int(uid in sfit|vfit),base=base,spatial_score=p,verified_score=v['follow_score'] if base else None,
            spatial=spatial,verified=verified,agreement=agreement,suppressed=base-agreement))
    return rows


def summarize(rows):
    result=[]
    for mode in ('base','spatial','verified','agreement'):
        lost=[r for r in rows if r['base'] and not r[mode]]
        def counts(group,label):
            return sum(r[mode] for r in rows if r['group']==group and r['label']==label)
        def neg(r): return r['status']=='negative'
        result.append(dict(method=mode,screen_healthy=counts('screen','Healthy'),screen_blast=counts('screen','Blast'),
            lost_blast=sum(r['status']=='blast' for r in lost),
            lost_accepted_or_unresolved=sum(r['status'] in ('possible','unresolved') for r in lost),
            cleared_negative=sum(neg(r) for r in lost),
            audit16_cleared=sum(neg(r) and r['role']=='audit' for r in lost),
            audit11_cleared=sum(r['role']=='audit' and r['original_verdict']=='approve_fp' for r in lost),
            outside_both_fits_cleared=sum(neg(r) and not r['either_fit'] for r in lost),
            benchmark_blast=counts('benchmark','Blast'),benchmark_brownspot=counts('benchmark','Brownspot'),
            archive_blast=counts('archive','Blast'),archive_healthy=counts('archive','Healthy'),
            all_alerts=sum(r[mode] for r in rows),changes='|'.join(r['id'] for r in lost)))
    return result


def main():
    assert sha(B/'controls.csv')==json.loads((B/'replayed.json').read_text())['controls']
    controls={r['id']:r for r in read(B/'controls.csv')+read(B/'held_controls.csv')}
    records,regions=external(controls)
    rows=combine(controls,records)
    result=summarize(rows)
    assert sum(r['base'] for r in rows)==608
    for n,table in [('external.csv',records),('regions.csv',regions),('all_photos.csv',rows),
                    ('changes.csv',[r for r in rows if r['suppressed']]),('summary.csv',result)]:
        write(E/n,table)
    files=[W/'photos.csv',LOCK,F/'followup.json',F/'followup_photos.csv',R/'triggers.npz',R/'regions.csv',
        B/'controls.csv',B/'held_controls.csv',S/'eval.csv',E/'external.py',*E.glob('*.csv')]
    info=dict(exploratory=True,photo_only=True,all_controls=len(rows),base_alerts=sum(r['base'] for r in rows),
        external_sources=len(records),external_proposals=len(regions),
        negative_photos_outside_both_fits=sum(r['status']=='negative' and not r['either_fit'] for r in rows),
        audit_updated_negative=sum(r['role']=='audit' and r['status']=='negative' for r in rows),
        audit_original_negative=sum(r['role']=='audit' and r['original_verdict']=='approve_fp' for r in rows),
        sha256={p.relative_to(O).as_posix():sha(p) for p in files})
    save(E/'checks.json',info)
    for r in result: print(r)
    print({k:v for k,v in info.items() if k!='sha256'})


if __name__=='__main__':
    main()

