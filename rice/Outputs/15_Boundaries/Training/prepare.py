"""Reuse frozen train-only and dev feature caches. Verify the exact 477-photo roster."""
from pathlib import Path
import sys,time,json
here=Path(__file__).resolve().parent
root=here.parents[1]
published=here.parent
logs=here/'logs'
cache15=here/'cache'
sys.path.insert(0,str(root/'13_Hard_Negatives/Training'))
import fit_cache as core
from fit_cache import torch,F,nn,readmodel,ckpt,savecsv,jsonout,digest,read,maps,raw,Image,msk,np,ds,extend,load,weights,sha,cache,label,ref
from PIL import ImageOps
manifest=root/'14_Encoder/Training/FTplus/logs'
torch.set_num_threads(5)
def setup():
    logs.mkdir(exist_ok=True);cache15.mkdir(exist_ok=True)
    rr=read(manifest/'train.csv')
    hh=read(manifest/'healthy.csv')
    assert len(rr)==477 and len(hh)==218
    assert len({r['id'] for r in rr})==len({r['sha'] for r in rr})==477
    assert rr[:391]==read(cache/'train.csv')
    assert not {r['sha'] for r in rr}&{r['sha'] for r in read(cache/'dev.csv')}
    assert all(json.loads((cache/(g+'_ready.json')).read_text())['encoder_sha']==sha for g in ('train','dev'))
    assert digest((manifest/'train.csv').read_bytes())==json.loads((manifest.parent/'settings.json').read_text())['input_manifest_sha']
    assert [(r['id'],r['sha']) for r in rr[259:]]==[(r['id'],r['sha256']) for r in hh]
    savecsv(logs/'train.csv',rr);savecsv(logs/'healthy.csv',hh)
    x=[]
    for i,r in enumerate(hh):
        p=root/r['photo']
        assert digest(p.read_bytes())==r['sha256']
        if i>=132:
            with Image.open(p) as im:x.append(raw(ImageOps.exif_transpose(im) if r['pool']=='extra' else im,512))
    t=time.time()
    enc,h=readmodel(weights)
    core.cache=cache15
    core.generate(enc,h,torch.stack(x),'extra')
    core.cache=cache
    print('Extra healthy ready',time.time()-t,flush=True)
if __name__=='__main__':setup()
