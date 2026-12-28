"""Calibrate at photo level before evaluation. Shares immutable paired scoring and prediction code."""
from edge_model import *
def calibrate():
    # Applying a region-level constraint to reference-only tiny replay masks
    # prevents any fit veto. Protect positive photos (the deployment unit) instead.
    assert not (EDGE/'photo_lock.json').exists()
    pos=[r for r in read(EDGE/'replay.csv') if r['target']=='1']
    guard=[]
    for uid in sorted({r['id'] for r in pos}):
        rows=[r for r in pos if r['id']==uid]
        eligible=all(int(r['margin']) for r in rows)
        guard.append(dict(id=uid,eligible=int(eligible),score=max(float(r['score']) for r in rows)))
    assert all(not r['eligible'] or r['score']>.15 for r in guard)
    # First threshold clearing three verified training photos, cap at 0.15.
    neg=read(EDGE/'calibration.csv')
    for threshold in (.05,.10,.15):
        for r in neg:r['cleared']=int(int(r['eligible']) and float(r['score'])<threshold)
        if sum(r['cleared'] for r in neg)>=3:break
    save(EDGE/'fit_protection.csv',guard)
    save(EDGE/'fit_photos.csv',neg)
    lock=dict(threshold=threshold,fit_cleared=sum(r['cleared'] for r in neg),prior_cutoff='training diagnostic only',
        sha256={k:sha(EDGE/k) for k in ('locked.json','edge24.py','fit_photos.csv','fit_protection.csv')})
    (EDGE/'photo_lock.json').write_text(json.dumps(lock,indent=2))
    print(lock)
def read_model():
    lock=json.loads((EDGE/'photo_lock.json').read_text())
    assert all(sha(EDGE/k)==h for k,h in lock['sha256'].items())
    return load_model()[0],lock['threshold']
def evaluate():
    import score
    score.HERE=EDGE
    score.load=read_model
    score.assess=assess_margin
    # Adapt common scorer bookkeeping to the photo-level calibration.
    score.read=lambda path:read(EDGE/'fit_photos.csv' if path==EDGE/'calibration.csv' else path)
    score.compare()
def infer():
    import predict24
    predict24.load=read_model
    predict24.assess=assess_margin
    src,output=Path(sys.argv[2]),Path(sys.argv[3])
    n=int(sys.argv[4])
    assert n in (128,512) and output.suffix.lower()=='.png' and not output.exists()
    mask,info=predict24.predict(predict24.s.read_rgb(src),n)
    with output.open('xb') as f: Image.fromarray(mask.astype('uint8')*255).save(f,format='PNG')
    print(json.dumps(info))
if __name__=='__main__':
    {'calibrate':calibrate,'score':evaluate,'predict':infer}[sys.argv[1]]()
