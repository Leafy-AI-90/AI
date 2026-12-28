"""Inspect localization stability on Joint_veto alerts in fit and dev only."""
from persistence import *
import csv,time
from samples import training,read
from dev_data import dev
torch.set_num_threads(4)
def photos():
    roster=read(HERE.parents[1]/"17_Multiscale/Training/logs/roster.csv")
    alerts=read(HERE.parent/"Leaf/audit.csv")
    assert len(alerts)==191
    keys={}
    for row in alerts:
        r=roster[int(row['index'])]
        assert r['index']==row['index'] and r['role']==row['role'] and r['kind']==row['kind']
        assert r['role'] in ('fit','dev')
        keys[r['id']]=r
    for r,im,a,_ in training(lambda r,p:r['id'] in keys):
        yield keys[r['id']],im.convert('RGB'),a
    for r,im,a,c,y in dev():
        if r['id'] in keys:
            yield keys[r['id']],im,a

def scores(r,im,a):
    pair=next(repeats([im]))
    vals=aligned(a,pair)
    assert np.isfinite(pair).all() and vals.shape[1]>0
    rec=dict(index=r['index'],role=r['role'],kind=r['kind'],core=vals.shape[1])
    for tag,w in [('both',vals.min(0)),('either',vals.max(0))]:
        for k in (1,16,64):
            rec[tag+str(k)]=float(np.partition(w,-k)[-k]) if len(w)>=k else 0.
    rec.update(decide(a,pair))
    assert rec['score']==rec['either1']
    return rec

if __name__=='__main__':
    start=time.perf_counter()
    with (HERE/'development.csv').open('w',newline='',encoding='utf8') as f:
        for i,params in enumerate(photos()):
            row=scores(*params)
            if not i:
                writer=csv.DictWriter(f,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            if i%20==0 or row['kind'] not in ('Blast','approved'):
                f.flush()
                print(i,round(time.perf_counter()-start,2),row,flush=True)
    assert i==190
