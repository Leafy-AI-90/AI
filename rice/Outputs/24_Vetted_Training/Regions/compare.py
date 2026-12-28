"""Paired audit of 128-grid review triggers, independently of segmentation."""
from concurrent.futures import ThreadPoolExecutor
from regions import HERE,ROOT,OUT,runner,load,apply,sha,save,read,proposals
from PIL import Image
from collections import defaultdict
import json
import numpy as np

def main():
    assert __debug__
    params=load()
    lock=json.loads((HERE/'locked.json').read_text())
    assert all(sha(HERE/k)==v for k,v in lock['provenance'].items())
    old=runner()
    s=old.s
    fusion,_=s.runner()
    split={q['id']:q for q in read(ROOT/'Split/eval.csv')}
    decisions={q['region_id']:q for q in read(ROOT/'Decisions/regions.csv')}
    controls=read(old.prev/'controls.csv')+read(old.prev/'held_controls.csv')
    assert len(split)==len(controls)==970
    assert sha(old.prev/'controls.csv')==old.jsonfile(old.prev/'replayed.json')['controls']
    images=[]
    regions=[]
    saved={}
    def check(q,im=None,a=None,c=None):
        uid=q['id']
        data=split[uid]
        assert q['joint_veto']==data['flag'] and q['label']==data['label'] and q['group']==data['group']
        rows=[]
        before=np.zeros((128,128),bool)
        after=before.copy()
        if data['flag']=='1':
            assert s.digest(im)==q['rgb_sha']
            assert fusion.screen_flags(im,a,c)['joint'] and not old.ref.gate(im,a,c)
            raw=fusion.candidate.filtered(a,c,im,128)[0]
            masks,components=apply(im,raw,params)
            for m,r in zip(masks,components,strict=True):
                before|=m
                if r['keep']:after|=m
                k=uid+'-R%02d'%r['ordinal']
                decision=''
                if data['group']=='screen' and q['label']=='Healthy':
                    rec=decisions[k]
                    path=OUT/'22_FP_Review'/rec['mask']
                    assert sha(path)==rec['mask_sha256']
                    with Image.open(path) as img:assert np.array_equal(m,np.asarray(img.convert('L'))>127)
                    decision=rec['decision']
                rows.append(dict(**data,region_id=k,decision=decision,**r))
        assert s.flag(before)==s.flag(after)==int(data['flag'])
        assert len(proposals(after))==sum(r['keep'] for r in rows)
        if data['group']=='benchmark':saved[uid]=(before,after)
        return dict(**data,before=len(rows),after=sum(r['keep'] for r in rows),alert=int(after.any())),rows

    for group in ('benchmark','screen'):
        ids,a,c,_=s.openmaps(group)
        rr,decode=s.data(group)
        prior=[q for q in controls if q['group']==group]
        assert ids==[q['id'] for q in prior]==[r['id'] for r in rr]
        def one(j):
            q=prior[j]
            return check(q,decode(rr[j]),a[j],c[j]) if q['joint_veto']=='1' else check(q)
        with ThreadPoolExecutor(3 if group=='screen' else 1) as pool:
            for image,block in pool.map(one,range(len(ids))):
                images.append(image)
                regions.extend(block)
        print(group,'replayed')
    archive={q['id']:q for q in read(old.prev.parent/'Data/manifest.csv') if q['split']!='train'}
    for q in controls:
        if q['group']!='archive':continue
        uid=q['id']
        src=old.prev.parent/'Data'/archive[uid]['path']
        path=old.prev/'Cache'/(uid+'.npz')
        assert sha(src)==archive[uid]['sha256'] and sha(path)==q['cache']
        with np.load(path) as z:image,block=check(q,s.read_rgb(src),z['a'],z['c'])
        images.append(image)
        regions.extend(block)
    assert len(images)==970 and {q['id'] for q in images}==set(split)
    reviewed=[r for r in regions if r['decision']]
    assert len(reviewed)==194 and {q['region_id'] for q in reviewed}==set(decisions)
    fit={r['region']:r for r in read(HERE/'fit.csv') if r['target']=='0'}
    for q in reviewed:
        if q['role']=='train':
            r=fit[q['region_id']]
            assert r['reason']==q['reason'] and abs(float(r['score'])-q['score'])<1e-5
    save(HERE/'photos.csv',images)
    save(HERE/'regions.csv',regions)
    save(HERE/'changes.csv',[r for r in regions if not r['keep']],list(regions[0]))
    groups=defaultdict(list)
    for r in reviewed:
        groups[r['role'],r['verdict'],r['decision']].append(r)
    summary=[]
    for (role,verdict,decision),rs in sorted(groups.items()):
        removed=[r['region_id'] for r in rs if not r['keep']]
        summary.append(dict(role=role,verdict=verdict,decision=decision,before=len(rs),after=len(rs)-len(removed),removed=len(removed),ids='|'.join(removed)))
    save(HERE/'summary.csv',summary)
    coverage(old,saved)
    files=['locked.json','compare.py','regions.csv','photos.csv','changes.csv','summary.csv','targets.csv','retention.csv','triggers.npz']
    (HERE/'scored.json').write_text(json.dumps({p:sha(HERE/p) for p in files},indent=2))

def coverage(old,saved):
    e=old.s.e
    d=e.ds()
    rr=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
    assert [r['id'] for r in rr]==list(saved) and len(saved)==48
    np.savez_compressed(HERE/'triggers.npz',ids=list(saved),before=[m[0] for m in saved.values()],after=[m[1] for m in saved.values()])
    historical={(int(q['grid']),q['id'],int(q['region'])):q for q in read(old.dest/'targets.csv') if q['model']=='joint_veto'}
    targets=[]
    for grid in (128,512):
        ids,final=old.load_mask('joint_veto',grid)
        assert list(saved)==ids
        for j,r in enumerate(rr):
            uid=r['id']
            if r['label']!='Blast':continue
            truth=np.asarray(d.pair(r)[1].resize((grid,grid),Image.Resampling.NEAREST))>127
            # No resampling of the immutable final segmentation. Only the 128
            # review queue is replicated to intersect with 512 targets.
            base=e.measure(truth,final[j],grid)[1]
            before,after=[e.measure(truth,m.repeat(grid//128,0).repeat(grid//128,1),grid)[1] for m in saved[uid]]
            for ref,a,b in zip(base,before,after,strict=True):
                h=historical[grid,uid,ref['region']]
                assert all(int(h[k])==ref[k] for k in ['area','matched','small','tiny','covered'])
                assert b['covered']<=a['covered']
                targets.append(dict(grid=grid,id=uid,region=ref['region'],area=ref['area'],small=ref['small'],tiny=ref['tiny'],seg_hit=ref['matched'],strict_before=a['matched'],strict_after=b['matched'],pixels_before=a['covered'],pixels_after=b['covered']))
    assert len(targets)==len(historical)
    save(HERE/'targets.csv',targets)
    report=[]
    for grid in [128,512]:
        for band in ['all','small','tiny','larger']:
            sub=[r for r in targets if r['grid']==grid and (band=='all' or r.get(band)==1 or (band=='larger' and not r['small']))]
            t=lambda k:sum(r[k] for r in sub)
            report.append(dict(grid=grid,band=band,targets=len(sub),seg_hits=t('seg_hit'),strict_before=t('strict_before'),strict_after=t('strict_after'),strict_lost=sum(r['strict_before']>r['strict_after'] for r in sub),touch_before=sum(r['pixels_before']>0 for r in sub),touch_after=sum(r['pixels_after']>0 for r in sub),reduced_overlap=sum(r['pixels_before']>r['pixels_after'] for r in sub),pixels_before=t('pixels_before'),pixels_after=t('pixels_after'),seg_hits_touched_before=sum(r['seg_hit'] and r['pixels_before']>0 for r in sub),seg_hits_touched_after=sum(r['seg_hit'] and r['pixels_after']>0 for r in sub)))
    save(HERE/'retention.csv',report)

if __name__=='__main__':main()
