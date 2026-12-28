"""Fit/dev audit, using frozen upstream maps and models only."""
import csv, sys, importlib.util
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
from samples import training, read
from fusion import screen_flags
from tiles import candidate
from margin import forest

HERE = Path(__file__).resolve().parent
UP = HERE.parents[1]/'17_Multiscale'
spec=importlib.util.spec_from_file_location('veto17',UP/'Blind/veto.py')
blind=importlib.util.module_from_spec(spec)
spec.loader.exec_module(blind)
candidate.torch.set_num_threads(2)
from dev_data import dev

def photos():
    rows={r['id']:r for r in read(UP/'Training/logs/roster.csv') if r['role'] in ('fit','dev')}
    assert len(rows)==507
    with np.load(UP/'Fusion/context.npz') as data:
        ctx=dict(zip(data['ids'],data['c']))
    assert set(ctx)<=rows.keys()
    def allow(r,p):
        if r['id'] not in rows: return False
        active=forest.components(forest.project(p))[1].max()>=8
        if active: assert r['id'] in ctx
        return active
    for r,im,a,y in training(allow):
        yield rows[r['id']],im.convert('RGB'),a,ctx[r['id']]
    for r,im,a,c,y in dev():
        if allow(r,a):
            yield rows[r['id']],im,a,c

def stage(im,a,c):
    if not screen_flags(im,a,c)['joint']: return 'raw'
    if blind.reason(im,a,c): return 'joint'
    return 'veto17'

if __name__=='__main__':
    from leaf import assess
    from collections import Counter
    counts=Counter()
    result=[]
    for r,im,a,c in photos():
        if stage(im,a,c)!='veto17': continue
        d=assess(im,a)
        if r['kind']=='Healthy' or d['eligible']:print(r['index'],d,flush=True)
        counts[r['role'],r['kind'],d['reason']]+=1
        result.append(dict(index=r['index'],role=r['role'],kind=r['kind'],score='',**{k:v for k,v in d.items() if k!='score'}))
        result[-1]['score']=d.get('score','')
    with (HERE/'audit.csv').open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)
    print(counts)

