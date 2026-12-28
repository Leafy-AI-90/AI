"""Read-only source checks and coverage audit of the saved trial outputs."""
from pathlib import Path
import csv,hashlib,json,statistics,sys
from collections import Counter,defaultdict
R=Path(__file__).resolve().parent
O=R.parent
B=O/'17_Multiscale/Blind/Benchmark'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,rows):
    with (R/p).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
    lock=json.loads((R/'evaluation_lock.json').read_text())
    assert lock['scorer']==sha(R/'evaluate.py')
    history=[]
    for folder,prefix,key,source in [(R,'','paired','trial.py'),(R/'Whole','whole_','whole','whole.py')]:
        assert lock[key]==sha(folder/'locked.json')
        selected=json.loads((folder/'locked.json').read_text())
        assert selected['trainer_sha']==sha(R/source) and selected['crops_sha']==sha(folder/'crops.csv')==sha(R/'crops.csv')
        rows=read(folder/'history.csv');assert len(rows)==30
        for tag,x in selected['weights'].items():
            assert x['sha256']==sha(folder/(tag+'.safetensors'))
            g=[r for r in rows if r['model']==tag]
            assert [int(r['epoch']) for r in g]==[1,2,4,8,16] and int(max(g,key=lambda r:float(r['objective']))['epoch'])==x['epoch']
            assert all((float(r['stage4_L2'])>0)==tag.startswith('stage4') for r in g)
        for arm in ('frozen','stage4'):
            for epoch in [1,2,4,8,16]:
                g=[r for r in rows if r['model'].startswith(arm) and int(r['epoch'])==epoch]
                assert len(g)==3
                history.append(dict(model=prefix+arm,epoch=epoch,**{'dice_'+r['seed']:float(r['dev_dice']) for r in g},
                    mean_dice=statistics.mean(float(r['dev_dice']) for r in g),mean_train_loss=statistics.mean(float(r['train_loss']) for r in g)))
    save('epochs.csv',history)
    flags=read(R/'screen.csv');summ=read(R/'screen_summary.csv')
    old={r['id']:r for r in read(B/'screen_photos.csv')}
    assert len(flags)==len({r['id'] for r in flags})==len(old)==894
    for r in flags:
        assert r['label']==old[r['id']]['label'] and r['current']==old[r['id']]['current']
        assert r['candidate']==r[lock['model']]
        assert int(r['after'])==max(int(r['current']),int(r['candidate']))
    for s in summ:
        pool=[r for r in flags if r['label']==s['label']]
        after=sum(max(int(r['current']),int(r[s['model']])) for r in pool)
        assert after==int(s['after'])
    detail=read(R/'per_image.csv')
    targets=read(R/'targets.csv')
    unmatched=Counter((r['model'],r['grid'],r['id']) for r in read(R/'unmatched.csv'))
    benchmark=read(R/'benchmark.csv')
    assert len(detail)==48*len(benchmark)==48*2*17
    for r in detail:
        assert unmatched[r['model'],r['grid'],r['id']]==int(r['unmatched'])
    for row in benchmark:
        g=[r for r in targets if r['model']==row['model'] and r['grid']==row['grid']]
        for key in ('tiny','small'):
            assert sum(int(r[key])*int(r['matched']) for r in g)==int(row[key])
            assert sum(int(r[key]) for r in g)==int(row['total_'+key])
        assert sum(int(r['matched']) for r in g)==int(row['matched'])
    import numpy as np
    d=R/'Dense';e=R/'Overlay'
    diagnostic=json.loads((d/'diagnostic_lock.json').read_text())
    assert diagnostic['scorer']==sha(R/'dense.py') and diagnostic['primary']==sha(R/'evaluation_lock.json')
    assert sha(R/'development.py')==json.loads((d/'dev_selected.json').read_text())['code']
    subset=read(d/'benchmark.csv')
    assert len(subset)==16*2*2*2
    index=defaultdict(list)
    for x in read(d/'per_image.csv'):
        if x['label']=='Blast':index[x['model'],x['verification'],x['mode'],x['grid']].append(x)
    for x in subset:
        block=index[x['model'],x['verification'],x['mode'],x['grid']]
        assert len(block)==30
        for key in ('matched','unmatched','small','tiny','splits','merges','tp','fp','fn'):
            assert sum(int(r[key]) for r in block)==int(x[key])
    unchanged=read(e/'screen_by_rule.csv')
    assert {x['id']:x['after'] for x in unchanged}=={uid:x['current'] for uid,x in old.items()}
    for n in [128,512]:
        q=next(x for x in read(e/'benchmark.csv') if int(x['grid'])==n)
        with np.load(e/f'masks_{n}.npz') as m,np.load(B/f'Masks/extra_veto_{n}.npz') as b:
            assert list(m['ids'])==list(b['ids']) and np.array_equal(m['prior'],b['pred'])
            p=m['positive_only'];a=m['all_photos'];prev=m['prior']
            assert not (prev&~p).any()
            assert int((p==a).all((1,2)).sum())==int(q['equal_dense_all48'])
            for uid,oldmask,mask in zip(m['ids'],prev,p):
                if not int(next(r for r in read(B/'benchmark_photos.csv') if r['id']==uid)['current']):
                    assert np.array_equal(oldmask,mask)
        promoted=[r for r in read(e/'targets.csv') if int(r['grid'])==n]
        assert sum(int(r['matched']) for r in promoted)==int(q['matched'])
        assert sum(int(r['change'])<0 for r in promoted)==int(q['losses'])
        assert sum(int(r['change'])>0 for r in promoted)==int(q['gains'])
        print('Positive-only masks',n,'prior retained, identical to all-photo masks:',q['equal_dense_all48'])
    print('Verified',lock['model'],len(flags),'photos,',len(targets),'target rows,',len(benchmark),'summaries')
    result={p.relative_to(R).as_posix():sha(p) for p in R.rglob('*') if p.is_file() and p.suffix in ('.py','.csv','.npz','.safetensors','.json') and p.name!='audit.json'}
    (R/'audit.json').write_text(json.dumps(result,indent=2))
def coverage():
    sys.path[:0]=[str(O/'06_Code/core'),str(O.parent/'RicePilot/Training/.deps')]
    from data import ds
    import numpy as np
    from scipy import ndimage as ndi
    from PIL import Image
    d=ds();ids=[r for r in d.rows if r['role'] in ('primary','challenge','external') and r['label']=='Blast']
    proposals=defaultdict(list)
    for row in read(R/'benchmark_candidates.csv'):proposals[row['id']].append(row)
    selected=json.loads((R/'evaluation_lock.json').read_text())['model']
    weights=json.loads((R/('Whole' if selected.startswith('whole_') else '')/'locked.json').read_text())['weights']
    thresholds={selected+'_'+str(k):weights[selected.removeprefix('whole_')+'_'+str(k)]['gate'] for k in (3101,3102,3103)}
    old={(r['id'],int(r['region'])):r for r in read(B/'targets.csv') if r['model']=='extra_veto' and r['grid']=='512'}
    records=[]
    for row in ids:
        uid=row['id']
        im,mark=d.pair(row)
        mask=np.asarray(mark.resize((512,512),Image.Resampling.NEAREST))>127
        lab,n=ndi.label(mask,np.ones((3,3)))
        for i in range(1,n+1):
            truth=old[uid,i]
            if truth['small']!='1':continue
            yy,xx=np.where(lab==i)
            assert len(xx)==int(truth['area'])
            x=((xx+.5)*im.width/512).astype(int);y=((yy+.5)*im.height/512).astype(int)
            any_hit=0;core_hit=0;accepted=0;parsed=0
            for q in proposals[uid]:
                dx=x-int(q['x']);dy=y-int(q['y'])
                if not ((dx>=-32)&(dx<32)&(dy>=-32)&(dy<32)).any():continue
                any_hit+=1
                core_hit+=int(((dx>=-12)&(dx<12)&(dy>=-12)&(dy<12)).any())
                accepted+=int(sum(float(q[k+'_score'])>t for k,t in thresholds.items())>=2)
                parsed+=int(int(q[selected+'_area512'])>0)
            records.append(dict(id=uid,region=i,tiny=truth['tiny'],joint_match=truth['matched'],windows_touching=any_hit,
                                windows_center_touching=core_hit,windows_verified=accepted,windows_producing_candidate=parsed))
    assert len(records)==133 and sum(int(r['tiny']) for r in records)==67
    save('coverage.csv',records)
    for tag in ('tiny','small'):
        rr=[r for r in records if tag=='small' or r['tiny']=='1']
        print(tag,'total',len(rr),'windows, centered, verified, with output',*[sum(int(r[k])>0 for r in rr) for k in list(records[0])[4:]])
if __name__=='__main__':
    if 'coverage' in sys.argv:coverage()
    if 'verify' in sys.argv:verify()

