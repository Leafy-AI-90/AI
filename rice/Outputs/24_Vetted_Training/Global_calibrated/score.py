"""Paired score with frozen historical controls. Never re-fit from this script."""
import sys,time
from concurrent.futures import ThreadPoolExecutor
from calibrate import BASE
from verifier import *
from calibrate import HERE, load, eligible
sys.path.insert(0,str(OUT/'21_Joint_Challenge/Benchmark'))
import control21 as old
s=old.s
ref=old.ref
joint='joint_veto'
prev=OUT/'20_Multileaf/Benchmark'

def compare():
    start=time.monotonic()
    lock=json.loads((HERE/'calibrated.json').read_text())
    assert all(sha(HERE/p)==h for p,h in lock['sha256'].items())
    settings=load()
    split={r['id']:r for r in read(ROOT/'Split/eval.csv')}
    assert len(split)==970
    decisions={r['region_id']:r for r in read(ROOT/'Decisions/regions.csv')}
    baseline=read(prev/'controls.csv')+read(prev/'held_controls.csv')
    assert sha(prev/'controls.csv')==old.jsonfile(prev/'replayed.json')['controls']
    assert {r['id'] for r in baseline}==set(split)
    fusion,_=s.runner()
    photos=[]
    regions=[]
    def apply(q,im=None,a=None,c=None):
        uid=q['id']
        r=split[uid]
        assert q['group']==r['group'] and q['label']==r['label'] and q[joint]==r['flag']
        flag=int(r['flag'])
        reason,vals='inactive',[]
        rr=[]
        if flag:
            assert s.digest(im)==q['rgb_sha']
            raw=fusion.candidate.filtered(a,c,im,128)[0]
            assert s.flag(raw)==int(q['A_filtered'])==1
            assert fusion.screen_flags(im,a,c)['joint'] and not ref.gate(im,a,c)
            reason,vals=assess(im,a,c,raw,settings)
            if q['group']=='screen' and q['label']=='Healthy':
                for j,(m,v) in enumerate(zip(proposals(raw),vals,strict=True),1):
                    rid=f'{uid}-R{j:02}'
                    rec=decisions[rid]
                    assert np.array_equal(m,np.asarray(Image.open(OUT/'22_FP_Review'/rec['mask']).convert('L'))>127)
                    rr.append(dict(id=uid,region_id=rid,score=v,decision=rec['decision'],role=r['role'],cleared=int(reason=='veto')))
        return dict(**r,A_filtered=int(q['A_filtered']),joint_veto=flag,vetted=flag-int(reason=='veto'),reason=reason,score=max(vals,default='')),rr

    for group in ('benchmark','screen'):
        ids,a,c,b=s.openmaps(group)
        records,load_rgb=s.data(group)
        prior=[q for q in baseline if q['group']==group]
        assert ids==[q['id'] for q in prior]==[r['id'] for r in records]
        def one(j):
            q=prior[j]
            if q[joint]=='0':return apply(q)
            return apply(q,load_rgb(records[j]),a[j],c[j])
        with ThreadPoolExecutor(3 if group=='screen' else 1) as pool:
            for j,(row,rr) in enumerate(pool.map(one,range(len(ids)))):
                photos.append(row)
                regions.extend(rr)
                if j%200==0: print(group,j,round(time.monotonic()-start,1))
    arcs={r['id']:r for r in read(prev.parent/'Data/manifest.csv') if r['split']!='train'}
    for q in [r for r in baseline if r['group']=='archive']:
        uid=q['id']
        src=prev.parent/'Data'/arcs[uid]['path']
        maps=prev/'Cache'/(uid+'.npz')
        assert sha(src)==arcs[uid]['sha256'] and sha(maps)==q['cache']
        with np.load(maps) as z: row,_=apply(q,s.read_rgb(src),z['a'],z['c'])
        photos.append(row)
    assert len(regions)==194 and {r['region_id'] for r in regions}==set(decisions)
    assert len(photos)==970
    original={r['id']:r for r in read(BASE/'photos.csv')}
    for r in photos:
        oldrow=original[r['id']]
        assert int(oldrow[joint])==r[joint] and oldrow['label']==r['label']
        if r[joint]:
            assert abs(float(oldrow['score'])-r['score'])<1e-10
            assert (oldrow['reason']==r['reason']) or (eligible(oldrow) and eligible(r))
        assert r['vetted']==r[joint]-int(eligible(oldrow) and float(oldrow['score'])<settings[1])
    save(HERE/'photos.csv',photos)
    save(HERE/'regions.csv',regions)
    keys=['group','role','label','verdict']
    blocks=sorted(set(tuple(q[k] for k in keys) for q in photos))
    summary=[]
    for key in blocks:
        rows=[r for r in photos if tuple(r[k] for k in keys)==key]
        totals={k:sum(v[k] for v in rows) for k in ('A_filtered',joint,'vetted')}
        lost=[r['id'] for r in rows if r[joint] and not r['vetted']]
        summary.append(dict(zip(keys,key),n=len(rows),**totals,cleared=len(lost),cleared_ids='|'.join(lost)))
        print(summary[-1])
    save(HERE/'summary.csv',summary)
    save(HERE/'changes.csv',[r for r in photos if r[joint]!=r['vetted']],list(photos[0]))
    masks(photos)
    differences={}
    for n in (128,512):
        with np.load(HERE/f'Masks/{joint}_{n}.npz') as p,np.load(HERE/f'Masks/vetted_{n}.npz') as q:
            assert np.array_equal(p['ids'],q['ids'])
            differences[str(n)]=int(np.sum(p['pred']!=q['pred']))
            assert differences[str(n)]==0
    assert all(int(r['lost'])==0 for r in read(HERE/'retention.csv'))
    report=dict(purpose=lock['purpose'],benchmark_changed_pixels=differences,seconds=time.monotonic()-start,sha256={p:sha(HERE/p) for p in ['score.py','calibrated.json','metrics.csv','summary.csv','photos.csv','regions.csv','retention.csv','targets.csv','changes.csv']})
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
        if n==128:assert all(s.flag(x)==r['vetted'] for x,r in zip(pred,pairs,strict=True))
        for name,mask in ((joint,base),('vetted',pred)):
            np.savez_compressed(dest/f'{name}_{n}.npz',ids=ids,pred=mask)
    e=s.e
    e.here=HERE
    e.names=[joint,'vetted']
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
            rr=[q for q in targets if q['model']=='vetted' and q['grid']==n and (band=='all' or q.get(band)=='1' or band=='larger' and q['small']=='0')]
            retention.append(dict(grid=n,band=band,total=len(rr),prior=sum(int(r['previous']) for r in rr),current=sum(int(r['matched']) for r in rr),lost=sum(int(r['change'])<0 for r in rr),gained=sum(int(r['change'])>0 for r in rr)))
    save(HERE/'retention.csv',retention)
if __name__=='__main__':compare()


