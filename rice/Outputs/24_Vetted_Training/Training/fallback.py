"""Apply the prespecified secondary rule to all 970 scored photos without changing primary results."""
from verifier import *
assert sha(HERE/'fallback.md')=='a32944967142f26bbd1403001ffc2aef165126dc06d6ce144b83383613adcca0'
info=json.loads((HERE/'scored.json').read_text())
for p,h in info['sha256'].items():assert sha(HERE/p)==h
dest=HERE/'Conservative'
dest.mkdir(exist_ok=True)
rows=read(HERE/'photos.csv')
assert any(r['reason']=='veto' and (r['label']=='Blast' or r['verdict']=='reject_fp') for r in rows)
for r in rows:
    if r['reason']=='veto' and float(r['score'])>=.10:
        r['reason']='retained'
        r['vetted']='1'
save(dest/'photos.csv',rows)
save(dest/'changes.csv',[r for r in rows if r['reason']=='veto'])
summary=read(HERE/'summary.csv')
for q in summary:
    block=[r for r in rows if all(q[k]==r[k] for k in ['group','role','verdict','label'])]
    q['vetted']=sum(int(r['vetted']) for r in block)
    q['cleared']=int(q['joint_veto'])-q['vetted']
    q['cleared_ids']='|'.join(r['id'] for r in block if r['reason']=='veto')
save(dest/'summary.csv',summary)
assert all(r['joint_veto']==r['vetted'] for r in rows if r['group']=='benchmark')
for n in (128,512):
    with np.load(HERE/f'Masks/joint_veto_{n}.npz') as base,np.load(HERE/f'Masks/vetted_{n}.npz') as new:
        assert np.array_equal(base['pred'],new['pred'])
save(dest/'retention.csv',read(HERE/'retention.csv'))
save(dest/'metrics.csv',read(HERE/'metrics.csv'))
print('conservative cleared',sum(q['cleared'] for q in summary))
