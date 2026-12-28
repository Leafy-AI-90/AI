"""Post hoc cutoff calibration on prior positive screen alerts only."""
import sys, json, hashlib, csv, math
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'Global'
sys.path.insert(0,str(BASE))
import verifier as v
from verifier import read, sha

PURPOSE=('Exploratory current-sample calibration only. Model selection, approach and 10% margin '
         'were chosen after reviewing historical and reserved results. Both are development data. '
         'Retention of the 451 prior screen Blast alerts is by construction. No independent validation.')
ANCHOR='ade1ff7d95db963a28be5914bf9430f186e00af0c1924a65ca67d7f58dd267cd'

def prior_blast():
    return [r for r in read(BASE/'photos.csv') if r['group']=='screen' and r['label']=='Blast' and r['joint_veto']=='1']

def eligible(r):
    return r['reason'] in ('veto','retained')

def calibrate():
    if not __debug__: raise RuntimeError('Use verification-enabled Python')
    assert sha(BASE/'scored.json')==ANCHOR
    for fn in ('scored.json','locked.json'):
        for name,digest in json.loads((BASE/fn).read_text())['sha256'].items():
            assert sha(BASE/name)==digest,name
    rows=prior_blast()
    assert len(rows)==len({r['id'] for r in rows})==451
    scores=[float(r['score']) for r in rows if eligible(r)]
    assert scores and all(math.isfinite(x) and 0<x<=1 for x in scores)
    floor=min(scores)
    threshold=.90*floor
    assert 0<threshold<v.load()[1]
    info=dict(purpose=PURPOSE,base='joint_veto',model='Global',prior_screen_blast=len(rows),
              eligible=len(scores),protected=len(rows)-len(scores),minimum_eligible=floor,
              rule='Veto only if eligible and score strictly below 0.90 times minimum eligible prior screen Blast score',
              threshold=threshold,refit=False,
              sha256={p:sha(HERE/p) for p in ['calibrate.py','score.py','run.ps1','../Global/scored.json',
              '../Global/locked.json','../Global/model.npz','../Global/prepare.py','../Global/verifier.py',
              '../Global/photos.csv','../Split/eval.csv','../Decisions/regions.csv']})
    path=HERE/'calibrated.json'
    if path.exists():
        assert json.loads(path.read_text())==info,'Calibrated inputs changed'
    else:
        path.write_text(json.dumps(info,indent=2))
    print(json.dumps(info,indent=2))

def load():
    # Inference uses frozen parameters and a scalar only. No input roster or per-photo scores.
    obj=json.loads((HERE/'calibrated.json').read_text())
    for p in ('calibrate.py','../Global/locked.json','../Global/model.npz','../Global/verifier.py','../Global/prepare.py'):
        if sha(HERE/p)!=obj['sha256'][p]:raise RuntimeError('Changed '+p)
    params,original=v.load()
    t=obj['threshold']
    if not 0<t<original or t!=.90*obj['minimum_eligible']:raise ValueError('Invalid threshold')
    return params,t

if __name__=='__main__':calibrate()
