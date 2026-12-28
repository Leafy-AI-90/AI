"""Audit training, reload and two-grid predictions without any benchmark images."""
from live import *
import csv,collections,time
from refine import refine
torch.set_num_threads(3)
log=here/'logs'
output=here/'checks'
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
@torch.inference_mode()
def check():
    output.mkdir(exist_ok=True)
    ids=read(log/'train.csv');healthy=read(log/'healthy.csv')
    assert len({r['sha'] for r in ids})==len(ids)==477
    uids={r['id'] for r in ids};hids={r['id'] for r in healthy}
    assert len(hids)==218
    assert ids==read(root.parent/'14_Encoder/Training/FTplus/logs/train.csv')
    exposures=read(log/'exposures.csv');mined=read(log/'mining.csv')
    assert len(exposures)==477*6 and len(mined)==218*6
    for ep in range(1,7):
        assert {r['id'] for r in exposures if int(r['epoch'])==ep}==uids
        assert {r['id'] for r in mined if int(r['epoch'])==ep}==hids
    assert all(int(r['top_pixels'])==2621 for r in mined)
    labels=read(log/'supervision.csv')
    dense=[r for r in labels if r['kind']=='Blast']
    partial=[r for r in labels if r['kind']=='approved']
    assert len(dense)==71 and len(partial)==95
    assert all(sum(int(r[k]) for k in ['inside','outside','thin'])==0 for r in partial)
    s={k:sum(int(r[k]) for r in labels) for k in ['count','small','tiny','inside','outside','thin']}
    lock=json.loads((here/'locked.json').read_text())
    history=read(log/'history.csv')
    assert len(history)==6 and max(history,key=lambda r:float(r['score']))['hash']==lock['hash']==sha(here/'model.safetensors')
    e0,h0=load_arm('A')
    for r in history:
        path=here/'epochs'/f"epoch_{int(r['epoch']):02d}.safetensors"
        assert sha(path)==r['hash']
        enc,head=readmodel(path)
        assert all(torch.equal(v,e0.state_dict()[k]) for k,v in enc.state_dict().items())
    e,h=load_arm('B')
    delta={k:(v-h0.state_dict()[k]).abs().max().item() for k,v in h.state_dict().items()}
    assert delta==json.loads((log/'changes.json').read_text()) and len(delta)==23
    assert all(v>0 for v in delta.values())
    checks=[]
    refs=[read(root.parent/'10_Round2/approved.csv')[0],healthy[0],healthy[-1]]
    for row in refs:
        j=next(i for i,r in enumerate(ids) if r['id']==row['id'])
        p=root.parent/row['photo']
        assert sha(p)==ids[j]['sha']
        im=read_image(p,'native')
        folder,prefix,index=(root.parent/'13_Hard_Negatives/Training/cache','train',j) if j<391 else (here/'cache','extra',j-391)
        feats=[torch.tensor(np.load(folder/f'{prefix}{i}.npy',mmap_mode='r')[index:index+1]) for i in range(5)]
        cached=h(feats).sigmoid()[0,0].numpy()
        teacher=h0(feats).sigmoid()[0,0].numpy()
        online=forward(e,h,inp(im,512)[None])[0,0].numpy()
        assert np.array_equal(cached>=.90,online>=.90)
        context=forward(*model('res256')[:2],inp(im,256)[None])[0,0].numpy()
        result=dict(id=row['id'],max_probability_diff=float(np.abs(cached-online).max()))
        for grid in [128,512]:
            expected=refine(im,teacher,context,cached,side=grid,mode='joint')
            t=time.time()
            actual,m=predict(im,'B','joint',grid)
            assert np.array_equal(expected,actual)
            result[str(grid)]=dict(**m,seconds=time.time()-t)
        assert result['128']['alert']==result['512']['alert']
        checks.append(result)
    report=dict(training_images=len(ids),exposures=len(exposures),healthy_mining_rows=len(mined),dense_images=len(dense),partial_excluded_from_boundary=len(partial),
                supervision=s,verified_snapshots=len(history),epoch=lock['epoch'],frozen_encoder=True,changed_decoder_tensors=len(delta),online=checks)
    (output/'audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
if __name__=='__main__':check()
