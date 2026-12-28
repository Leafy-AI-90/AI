"""Post-fit integrity review. No held-out evaluation images."""
from live import *
import csv,time
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check():
    assert (here/'logs/exposures.csv').read_bytes()==(here/'control/logs/exposures.csv').read_bytes()
    x=rows(here/'logs/exposures.csv')
    mined=rows(here/'logs/mining.csv')
    comp=rows(here/'logs/components.csv')
    assert len(x)==391*8 and len(mined)==225*8 and len(comp)==166
    train=rows(here/'cache/train.csv')
    for e in range(1,9):
        assert {r['id'] for r in x if int(r['epoch'])==e}=={r['id'] for r in train}
        assert {r['id'] for r in mined if int(r['epoch'])==e}=={r['id'] for r in train if r['kind'] in ['Brownspot','Healthy']}
    reports={}
    for arm,out in [('HN',here),('control',here/'control')]:
        m=rows(out/'logs/history.csv')
        assert len(m)==8
        for r in m:assert r['hash']==hashfile(out/'epochs'/f"epoch_{int(r['epoch']):02d}.safetensors")
        best=max(m,key=lambda r:float(r['score']))
        lock=json.loads((out/'locked.json').read_text())
        assert best['hash']==hashfile(out/'model.safetensors')==lock['hash']
        a=rows(out/'logs/train_alerts.csv')
        assert len(a)==391
        reports[arm]=dict(best_epoch=int(best['epoch']),all_eight_verified=True,
            train_raw_counts={k:{s:sum(int(r[s]) for r in a if r['kind']==k) for s in ['teacher','selected']} for k in ['Blast','Brownspot','approved','Healthy']})
    qa=dict(train_photos=391,passes_per_arm=8,ordered_exposures_identical=True,negative_mining_rows=len(mined),balanced_components=sum(int(r['components']) for r in comp),area_le_64_pixels_512=sum(int(r['area_le_64']) for r in comp),arms=reports)
    print(json.dumps(qa))
    trial=[]
    for name,photo in [('approved',rows(root.parent/'10_Round2/approved.csv')[0]),('healthy',rows(root.parent/'12_Augmentation/Healthy/train.csv')[0])]:
        j=next(i for i,r in enumerate(train) if r['id']==photo['id'])
        p=root.parent/photo['photo']
        assert hashfile(p)==train[j]['sha']
        im=read_image(p,'native')
        for modelname,tag in [('HN','student'),('control','control'),('A','teacher')]:
            expected=np.load(here/'cache'/f'train_{tag}.npy',mmap_mode='r')[j]>=.9
            current,_=predict(im,modelname,'raw',512)
            assert np.array_equal(expected,current)
            trial.append(dict(id=photo['id'],model=modelname,raw512_matches_cache=True))
        for arm in ['HN8','control8']:
            m,pred=predict(im,arm,'verify',128)
            assert m.shape==(128,128)
            trial.append(dict(id=photo['id'],last_epoch=pred))
        for grid in [128,512]:
            t=time.time()
            base,b=predict(im,'A','filtered',grid)
            t1=time.time()
            proposed,a=predict(im,'HN','verify',grid)
            t2=time.time()
            assert np.array_equal(proposed,base) or not proposed.any()
            trial.append(dict(id=photo['id'],grid=grid,incumbent=b,candidate=a,incumbent_seconds=t1-t,candidate_seconds=t2-t1))
    qa['inference_checks']=trial
    (here/'logs/integrity.json').write_text(json.dumps(qa,indent=2))
    print('PASS',flush=True)
if __name__=='__main__':check()
