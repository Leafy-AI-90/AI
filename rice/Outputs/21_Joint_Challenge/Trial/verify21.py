"""Replay native source bytes and compare with all saved supplementary masks."""
from trial21 import *
from data import ds
import io, csv, time
def run():
    d=ds()
    names={'baseline':'joint_veto','tile':'Tile','persistence':'Persistence','both':'Both'}
    rows={r['id']:r for r in d.rows if r['role'] in ('primary','challenge','external')}
    checks=[]
    for uid in ['PS78','RB11','PS77']:
        t=time.monotonic()
        r=rows[uid]
        source=d.read(r['photo'])
        assert hashlib.sha256(source).hexdigest()==r['sha']
        im=jv.read_rgb(io.BytesIO(source))
        trial=evaluate(im,MODES)
        for mode,(masks,info) in trial.items():
            for n,mask in masks.items():
                path=ROUND/'Supplement/Masks'/f'{names[mode]}_{n}.npz'
                with np.load(path) as z:
                    ref=z['pred'][list(z['ids']).index(uid)]
                mismatch=int((mask!=ref).sum())
                checks.append(dict(id=uid,width=im.width,height=im.height,mode=mode,grid=n,alert=info['alert'],
                    pixels=int(mask.sum()),delta=info['delta'][n],different=mismatch,source_sha256=r['sha']))
                assert not mismatch,checks[-1]
        print(uid,round(time.monotonic()-t,2),trial['both'][1],flush=True)
    with (HERE/'parity.csv').open('w',newline='',encoding='utf8') as f:
        out=csv.DictWriter(f,fieldnames=checks[0]);out.writeheader();out.writerows(checks)
    print('Matched masks',len(checks))
if __name__=='__main__':run()
