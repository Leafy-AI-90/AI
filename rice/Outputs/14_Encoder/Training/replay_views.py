"""Reproduce every recorded healthy-view hash directly from its source photograph."""
from pathlib import Path
from collections import Counter
import refine as f
import sys,json
from PIL import Image,ImageOps

def replay(supplementary):
    folder=f.here/'FTplus' if supplementary else f.here
    settings=json.loads((folder/'settings.json').read_text())
    f.seed=settings['seed']
    train=f.read(folder/'logs/train.csv')
    rows=f.read(folder/'logs/healthy.csv')
    ids={r['id']:i for i,r in enumerate(train)}
    data=f.read(folder/'logs/exposures.csv')
    healthy=[u for u in data if u['kind']=='Healthy']
    logs={(u['id'],int(u['epoch'])):u for u in healthy}
    assert len(logs)==len(healthy)==settings['epochs']*len(rows)
    hashes=set();counts=Counter()
    for r in rows:
        uid=r['id']
        j=ids[uid]
        p=f.root/r['photo']
        assert f.digest(p.read_bytes())==r['sha256']==train[j]['sha']
        with Image.open(p) as im:
            raw=f.raw(ImageOps.exif_transpose(im) if r['pool']=='extra' else im,512)
        for ep in range(1,settings['epochs']+1):
            _,_,params=f.transform(ep,j,{j:raw},None,None,None,None)
            assert all(str(v)==logs[uid,ep][k] for k,v in params.items()),(uid,ep)
            hashes.add(params['pixel_hash'])
            counts[r['pool']]+=1
    print(folder.name,len(hashes),counts,flush=True)
    return dict(verified_views=len(logs),distinct_hashes=len(hashes),exposures_by_pool=dict(counts)),hashes
if __name__=='__main__':
    f.torch.set_num_threads(2)
    primary,a=replay(False)
    secondary,b=replay(True)
    f.jsonout(f.here/'checks/views.json',dict(primary=primary,secondary=secondary,unique_views_across_stages=len(a|b),repeat_view_hashes=len(a&b)))

