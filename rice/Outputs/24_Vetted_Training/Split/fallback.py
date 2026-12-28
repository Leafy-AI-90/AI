"""Check locked 0.10 fallback from the common scores, including guard decisions."""
from overlap import *

def verify():
    if not __debug__: raise RuntimeError('Run without -O')
    primary=read(training/'photos.csv')
    baseline={r['id']:r for r in read(here/'eval.csv')}
    assert len(primary)==len(baseline)==970
    conservative=training/'Conservative'
    expected={r['id']:int(r['joint_veto'])-int(r['reason']=='veto' and float(r['score'])<.10) for r in primary}
    if (conservative/'photos.csv').is_file():
        actual=read(conservative/'photos.csv')
        assert len(actual)==970 and {r['id']:int(r['vetted']) for r in actual}==expected
        print('Saved fallback photo file verified.')
    for r in primary:
        assert r['joint_veto']==baseline[r['id']]['flag']
        if r['role']=='benchmark':
            assert expected[r['id']]==int(r['joint_veto'])==int(r['vetted'])
    rows=[]
    for c in read(here/'cohorts.csv'):
        k=c['cohort']
        if k=='previously_quiet': block=[r for r in primary if r['role']=='quiet']
        elif k.startswith('healthy_outside'): block=[r for r in primary if r['group']=='screen' and r['label']=='Healthy' and r['role']!='train']
        elif k.startswith('historical_healthy'): block=[r for r in primary if r['group']=='screen' and r['label']=='Healthy']
        elif k.startswith('historical_rifat'): block=[r for r in primary if r['group']=='screen']
        else: block=[r for r in primary if k in [r['role'],r['role']+'_'+r['verdict'],r['role']+'_'+r['label']]]
        assert int(c['photos'])==len(block) and int(c['vetted'])==sum(int(r['vetted']) for r in block)
        lost=[r['id'] for r in block if int(r['joint_veto'])>expected[r['id']]]
        rows.append(dict(cohort=k,photos=len(block),baseline=c['baseline'],primary=c['vetted'],fallback=sum(expected[r['id']] for r in block),fallback_cleared=len(lost),cleared_ids='|'.join(lost)))
    write('fallback.csv',rows)
    for r in rows: print(r['cohort'],r['baseline'],r['primary'],r['fallback'],r['cleared_ids'])
if __name__=='__main__': verify()
