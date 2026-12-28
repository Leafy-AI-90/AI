"""Check both reviewed checkpoints against decisions, sampler order, and stored training logs."""
import csv,hashlib,json
from collections import Counter
from pathlib import Path
here=Path(__file__).resolve().parent
published=here.parent
root=published.parent
def read(p):
    with open(p,newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def meta(p):return json.loads(p.read_text(encoding='utf8'))
approved=read(published/'approved.csv')
decisions=read(published/'Decisions/user_decisions.csv')
assert len(decisions)==95
explicit={'Hasan0078','Hasan0253','Hasan0176'}
included={r['id']:r for r in decisions if r['decision']=='accept' or r['id'] in explicit}
assert len(included)==76 and {r['id'] for r in approved}==set(included)
assert {r['id'] for r in approved if r['action']=='additions'}=={'Hasan0085','Hasan0092','Hasan0290','Rifat0437'}
for r in approved:
    assert r['approved_v1']=='1'
    assert digest(root/r['mask'])==r['mask_sha256']==included[r['id']]['mask_sha256']
    assert digest(root/r['photo'])==r['image_sha256']
base=read(root/'04_Models/encoder/training.csv')
expected={r['id']:r['sha'] for r in base}|{r['id']:r['image_sha256'] for r in approved}
assert len(expected)==len(set(expected.values()))==240
data={};steps=[]
for size in [256,512]:
    run=here/f'res{size}'
    settings=meta(run/'settings.json')
    assert settings['source_sha']==digest(published/'approved.csv')
    fit=read(run/'training.csv');train={r['id']:r['sha'] for r in fit}
    assert len(fit)==240 and train==expected
    partial=[r for r in fit if r['kind']=='approved']
    assert len(partial)==76 and {r['id'] for r in partial}==set(included)
    assert {r['id'] for r in partial if float(r['weight'])==.5}=={'Hasan0074','Hasan0078'}
    mp=[int(r['mark_pixels']) for r in partial];cp=[int(r['clear_pixels']) for r in partial]
    assert min(mp)>0 and min(cp)>0
    if not (run/'locked.json').exists():
        print('Unfinished',size,'min mark pixels',min(mp),'min clear pixels',min(cp))
        continue
    lock=meta(run/'locked.json')
    assert digest(run/'model.safetensors')==lock['hash'] and min(lock['encoder_stage_changes'])>0
    hist=read(run/'history.csv');assert len(hist)==4
    top=max(hist,key=lambda x:float(x['score']))
    assert int(top['epoch'])==lock['epoch'] and abs(float(top['score'])-lock['score'])<1e-6
    log=read(run/'exposures.csv')
    assert len(log)==4*240
    for e in range(1,5):assert Counter(r['id'] for r in log if int(r['epoch'])==e)==Counter(train.keys())
    steps.append(log)
    data[size]=dict(epoch=lock['epoch'],training_photo_ids=240,approved=76,reviewed_mark_px=sum(mp),clear_patch_px=sum(cp),minimum_mark_px=min(mp),minimum_clear_px=min(cp),selected_exposures=lock['epoch']*240,weights_sha256=lock['hash'])
if len(steps)==2:
    assert steps[0]==steps[1]
    data['identical_schedule']=True
    (here/'audit.json').write_text(json.dumps(data,indent=2),encoding='utf8')
print(data)

