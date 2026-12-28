"""Freeze all decisions before evaluation. Never optimize against a historical score."""
from safe_guard import *
def train():
    if (HERE/'locked.json').exists() or (HERE/'prototypes.npz').exists():
        raise FileExistsError('Reproduce in a fresh sibling folder')
    rows=read(HERE/'fit.csv')
    for r in rows:
        for k in list(r)[4:]:r[k]=float(r[k])
    assert len(rows)==len(set(r['id'] for r in rows))==202
    assert {r['id'] for r in rows if not r['target']}=={r['image_id'] for r in read(ROOT/'Split/train.csv')}
    w=fit(rows)
    cal=[]
    for r in rows:
        reason,v=decision(r,w)
        group_fit=fit([p for p in rows if p['group']!=r['group']])
        alt,cv=decision(r,group_fit)
        cal.append(dict(id=r['id'],target=int(r['target']),role=r['role'],reason=reason,score=v,
            cleared=int(reason=='veto'),cv_reason=alt,cv_score=cv,cv_cleared=int(alt=='veto')))
    assert all(not (r['cleared'] or r['cv_cleared']) for r in cal if r['target'])
    save(HERE/'calibration.csv',cal)
    np.savez_compressed(HERE/'prototypes.npz',**w)
    keys=['extract.py','safe_guard.py','train.py','evaluate.py','run.ps1','prototypes.npz','fit.csv','calibration.csv',
          '../Split/train.csv','../Training/verifier.py','../Training/score.py','../../17_Multiscale/Fusion/context.npz',
          '../../17_Multiscale/Fusion/margin_features.csv','../../17_Multiscale/Training/logs/roster.csv',
          '../../17_Multiscale/Blind/veto.py']
    info=dict(base='joint_veto',method='two-view nearest prototypes with fixed guards',cutoff=1.,
        negatives=26,triggers=46,positives=176,previous_dev=sum(r['role']=='dev' for r in rows),
        cleared=sum(r['cleared'] for r in cal),cv_cleared=sum(r['cv_cleared'] for r in cal),
        sha256={k:sha(HERE/k) for k in keys})
    (HERE/'locked.json').write_text(json.dumps(info,indent=2))
    print(info)
    assert all(np.array_equal(w[k],v) for k,v in load().items())
if __name__=='__main__':train()

