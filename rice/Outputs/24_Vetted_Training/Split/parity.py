"""Compare all logged training inputs to a fresh original-file decode. No fitting."""
from overlap import *
from scipy import ndimage
sys.path.insert(0,str(training))
import verifier as v

def parity():
    if not __debug__: raise RuntimeError('Run without -O')
    lock=json.loads((training/'locked.json').read_bytes())
    assert all(sha(training/name)==value for name,value in lock['sha256'].items())
    replay=read(training/'replay.csv')
    cal=read(training/'calibration.csv')
    fit=read(here/'train.csv')
    neg=[r for r in replay if r['target']=='0']
    pos=[r for r in replay if r['target']=='1']
    assert len(neg)==len(fit)==46 and len(pos)==689 and len(replay)==735
    assert {(r['id'],r['region_id'],int(r['area512'])) for r in neg}=={(r['image_id'],r['region_id'],int(r['area'])*16) for r in fit}
    assert {r['id'] for r in cal}=={r['image_id'] for r in fit} and len(cal)==26
    candidates=[.25,.30,.35,.40]
    assert lock['threshold']==next((t for t in candidates if sum(int(r['eligible']) and float(r['score'])<t for r in cal)>=4),.40)
    lookup={r['id']:r for r in read(here/'positive_checks.csv')}
    assert Counter(r['id'] for r in pos)=={i:int(r['components']) for i,r in lookup.items()}
    images={r['id']:r for r in read(out/'04_Models/encoder/training.csv')+read(out/'10_Round2/approved.csv')}
    cache=out/'13_Hard_Negatives/Training/cache'
    x=np.load(cache/'train0.npy',mmap_mode='r')
    y=np.load(cache/'targets.npy',mmap_mode='r')
    done={}
    n_small=0
    tiny_trigger=0
    mismatch=0
    scores={}
    w,_=v.load()
    def score(rgb,m):
        f=v.features(rgb,m)
        z=np.clip((f-w['mu'].numpy())/w['sd'].numpy(),-3.,3.)
        return float(1/(1+np.exp(-(z@w['w'].numpy()+w['bias'].item()))))
    def serving(im):
        raw=np.array(im.resize((512,512),Image.Resampling.BICUBIC),dtype=np.int32)
        rgb=((raw[::2,::2]+raw[1::2,::2]+raw[::2,1::2]+raw[1::2,1::2])/4).astype(np.float32)
        assert np.array_equal(rgb,v.rgb256(im))
        return rgb
    for r in fit:
        with Image.open(review/r['image']) as im:
            rgb=serving(ImageOps.exif_transpose(im).convert('RGB'))
        with Image.open(review/r['mask']) as m:
            mask=np.array(m.resize((256,256),Image.Resampling.NEAREST))>127
        scores[r['image_id'],r['region_id']]=score(rgb,mask)
    with ZipFile(Path.home()/'Downloads/Rice_handoff.zip') as z:
        for j,r in enumerate(read(cache/'train.csv')):
            uid=r['id']
            if uid not in lookup: continue
            meta=lookup[uid]
            def raw(key):
                path=images[uid][key]
                return (out/path).read_bytes() if meta['kind']=='approved' else z.read('Rice_handoff/'+path)
            b=raw('photo')
            assert hashlib.sha256(b).hexdigest()==meta['file_sha256']==r['sha']
            with Image.open(BytesIO(b)) as im:
                rgb=serving(ImageOps.exif_transpose(im).convert('RGB'))
            p=x[j].reshape(3,2,2,128,128).transpose(3,1,4,2,0).reshape(256,256,3)
            restored=(np.rint((p*[.229,.224,.225]+[.485,.456,.406])*1020)/4).astype(np.float32)
            assert np.array_equal(restored,rgb),uid
            with Image.open(BytesIO(raw('mask'))) as im:
                mark=np.asarray(im.convert('L').resize((512,512),Image.Resampling.NEAREST))>127
            assert np.array_equal(mark,y[j].astype(bool)),uid
            lab,n=ndimage.label(mark,np.ones((3,3),bool))
            assert n==int(meta['components'])
            for k in range(1,n+1):
                mask=lab==k
                marked=mask.reshape(256,2,256,2).any(axis=(1,3))
                scores[uid,str(k)]=score(rgb,marked)
                done[uid,str(k)]=int(mask.sum())
                n_small+=int(marked.sum()<32)
                tiny_trigger+=int(mask.sum()<128)
                mismatch+=int(not np.array_equal(marked,v.expand(marked[::2,::2])))
    assert done=={(r['id'],r['region_id']):int(r['area512']) for r in pos}
    delta=max(abs(scores[r['id'],r['region_id']]-float(r['score'])) for r in replay)
    assert delta<1e-6
    result=dict(checked_ledger_entries=len(replay),calibration_photos=len(cal),cutoff=lock['threshold'],
                original_rgb_comparisons=len(lookup),rgb_channel_values=len(lookup)*256*256*3,
                rgb_mismatches=0,mask_mismatches=0,maximum_score_error=delta,
                positives_smaller_than_minimum_proposal_256=n_small,
                positives_smaller_than_minimum_proposal_512=tiny_trigger,
                positives_not_aligned_to_128_cells=mismatch,model_sha256=lock['sha256']['model.safetensors'])
    (here/'parity.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(result)
if __name__=='__main__': parity()
