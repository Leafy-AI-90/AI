"""Focused inference parity tests. Output stays inside Checks. Does not change any thresholds."""
from candidate import *
from eval_fixed import ds
from io import BytesIO
from PIL import ImageOps
import csv,time
checks=HERE/'Checks'
results=HERE/'Results'
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    checks.mkdir(exist_ok=True)
    metadata=json.loads((results/'selection_check.json').read_text())
    for k,v in metadata['hashes'].items():assert sha(HERE/k)==v,k
    modules()
    import importlib.util
    spec=importlib.util.spec_from_file_location("independent_compare",HERE/'compare.py')
    baseline=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    score=baseline.predict
    archive=ds()
    samples=['RB13','Blast/BLAST2_031.JPG','PS79','Healthy0058','Healthy0238']
    screen={r['id']:r for r in read(HERE.parents[1]/'09_Reviewed/Benchmark/res512_screen.csv')}
    recorded={(r['model'],r['id']):r for r in read(results/'photos.csv')}
    entries=[];begin=time.time()
    for uid in samples:
        draft=uid.startswith('Healthy')
        if draft:
            im=read_image(HERE.parents[1]/'02_Sources/JournalData'/screen[uid]['path'],'screen')
        else:
            r=next(r for r in archive.rows if r['id']==uid)
            jpeg=archive.read(r['photo'])
            assert hashlib.sha256(jpeg).hexdigest()==r['sha']
            with Image.open(BytesIO(jpeg)) as src:im=ImageOps.exif_transpose(src).convert('RGB')
        maps=evidence(im)
        if draft:
            cached=[]
            for tag in ['A','context','B']:
                fn=HERE.parent/'Maps'/(tag+'_screen.npy')
                manifest=json.loads(fn.with_suffix('.json').read_text())
                j=manifest['ids'].index(uid)
                cached.append(np.load(fn,mmap_mode='r')[j])
        for side in [128,512]:
            if draft:
                expected=score(im,*cached,side)
                basis='screen alert and pixel counts plus cached-map replay' if side==128 else 'cached-map replay only'
            else:
                expected={}
                for name in ['A_filtered',*modes]:
                    with np.load(results/'Masks'/f'{name}_{side}.npz') as f:
                        expected[name]=f['pred'][list(f['ids']).index(uid)]
                basis='archived scored mask'
            for mode in modes:
                mask,info=output(im,maps,mode,side)
                d=int(np.count_nonzero(mask!=expected[mode]))
                assert d==0,(uid,mode,side,d)
                if draft and side==128:
                    row=recorded[mode,uid]
                    assert [info['pixels'],info['largestAt128'],int(info['alert'])]==[int(row[q]) for q in ['pixels','largest','flag']]
                entries.append(dict(id=uid,comparison=basis,**info,disagreement_pixels=d,
                    changed_vs_incumbent=int((mask!=expected['A_filtered']).sum())))
                if mode=='combined':
                    dst=checks/(uid.replace('/','_')+f'_{side}.png')
                    Image.fromarray(mask.astype(np.uint8)*255).save(dst)
            if draft:
                for name,alias in [('A_filtered','default'),('combined','combined'),('suppress','suppress')]:
                    p=checks/f'{uid}_{alias}{side}.png'
                    if p.is_file():
                        assert np.array_equal(np.asarray(Image.open(p))>0,expected[name])
        print('Verified',uid,flush=True)
    assert len(entries)==30
    with (checks/'parity.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=entries[0]);w.writeheader();w.writerows(entries)
    assert sha(HERE.parent/'selected.json')==metadata['hashes']['../selected.json']
    print('PASS',len(entries),round(time.time()-begin,2),flush=True)
if __name__=='__main__':main()
