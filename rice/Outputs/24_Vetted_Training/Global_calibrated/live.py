"""Research-only whole-photo cutoff. No review data in predict()."""
from pathlib import Path
import argparse, io, json, sys
import numpy as np
from PIL import Image,ImageOps
import torch
from calibrate import HERE, load, v, read, sha, prior_blast, eligible
sys.path.insert(0,str(v.OUT/'21_Joint_Challenge/Benchmark'))
from control21 import s,ref

def classify(im,a,c,fusion,params):
    joint=bool(fusion.screen_flags(im,a,c)['joint'])
    dropped=joint and ref.gate(im,a,c)
    baseline=joint and not dropped
    if baseline:
        raw=fusion.candidate.filtered(a,c,im,128)[0]
        reason,vals=v.assess(im,a,c,raw,params)
    else:
        reason,vals='inactive',[]
    return dict(joint_veto=int(baseline),alert=int(baseline and reason!='veto'),
                reason=reason,score=max(vals,default=None),threshold=params[1]),dropped

def masks(im,maps,fusion,grids,status,dropped):
    a,c,b,m=maps
    previous={}
    current={}
    for n in grids:
        base=fusion.variants(im,a,c,b,m,side=n)['joint'] if not dropped else np.zeros((n,n),bool)
        previous[n]=base
        current[n]=np.zeros_like(base) if status['reason']=='veto' else base.copy()
        if n==128:
            assert s.flag(base)==status['joint_veto'] and s.flag(current[n])==status['alert']
    return previous,current

@torch.inference_mode()
def predict(im,grids,runner,params):
    fusion,network=runner
    a,c,b=fusion.candidate.evidence(im)
    status,dropped=classify(im,a,c,fusion,params)
    maps=(a,c,b,s.new_map(im,a,c,network))
    previous,current=masks(im,maps,fusion,grids,status,dropped)
    return status,previous,current,maps

def variants(im):
    yield 'mirror',ImageOps.mirror(im)
    for quality in (95,90,85):
        stream=io.BytesIO()
        im.save(stream,format='JPEG',quality=quality)
        stream.seek(0)
        with Image.open(stream) as altered:
            yield 'jpeg'+str(quality),altered.convert('RGB')

@torch.inference_mode()
def verify():
    report=json.loads((HERE/'scored.json').read_text())
    assert all(sha(HERE/name)==h for name,h in report['sha256'].items())
    changed=read(HERE/'changes.csv')
    assert len(changed)==1 and changed[0]['verdict']=='approve_fp'
    nearest=min((r for r in prior_blast() if eligible(r)),key=lambda r:float(r['score']))
    ids,a,c,b,m=ref.probabilities('screen')
    records,decode=s.data('screen')
    controls={r['id']:r for r in read(v.OUT/'20_Multileaf/Benchmark/controls.csv')}
    results={r['id']:r for r in read(HERE/'photos.csv')}
    params=load()
    runner=s.runner()
    fusion=runner[0]
    samples=[]
    stress=[]
    out=HERE/'Live'
    out.mkdir(exist_ok=True)
    for name,record in [('cleared',changed[0]),('lowest_eligible_blast',nearest)]:
        uid=record['id']
        row=results[uid]
        j=ids.index(uid)
        assert records[j]['id']==uid
        im=decode(records[j])
        assert s.digest(im)==controls[uid]['rgb_sha']
        grids=(128,512)
        live,old,new,fresh=predict(im,grids,runner,params)
        archived=(a[j],c[j],b[j],m[j])
        cached,dropped=classify(im,a[j],c[j],fusion,params)
        prev,cur=masks(im,archived,fusion,grids,cached,dropped)
        assert live['reason']==cached['reason']==row['reason']
        assert live['alert']==cached['alert']==int(row['vetted'])
        assert abs(cached['score']-float(row['score']))<1e-10
        gap=abs(live['score']-cached['score'])
        assert gap<1e-5
        diffs={k+'_max_abs_diff':float(np.abs(x-y).max()) for k,x,y in zip('ACBM',fresh,archived,strict=True)}
        for n in grids:
            for key,mask in [('before',old[n]),('after',new[n])]:
                Image.fromarray(mask.astype('uint8')*255).save(out/f'{name}_{key}_{n}.png')
            item=dict(id=uid,case=name,grid=n,**live,cached_score=cached['score'],score_diff=gap,
                      before_pixels=int(old[n].sum()),after_pixels=int(new[n].sum()),
                      before_vs_cache=int((old[n]!=prev[n]).sum()),after_vs_cache=int((new[n]!=cur[n]).sum()),
                      **diffs)
            print(item)
            samples.append(item)
        for version,alt in [('original',im),*variants(im)]:
            aa,cc,_=fusion.candidate.evidence(alt)
            state,_=classify(alt,aa,cc,fusion,params)
            stress.append(dict(id=uid,case=name,transform=version,**state))
            print(stress[-1])
    v.save(HERE/'live.csv',samples)
    v.save(HERE/'robustness.csv',stress)
    assert all(not r['before_vs_cache'] and not r['after_vs_cache'] for r in samples)
    paths=['calibrated.json','scored.json','live.py','live.csv','robustness.csv',*sorted('Live/'+p.name for p in out.glob('*.png'))]
    obj=dict(purpose=report['purpose'],sha256={p:sha(HERE/p) for p in paths})
    (HERE/'verified.json').write_text(json.dumps(obj,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    cmd=p.add_subparsers(dest='task',required=True)
    cmd.add_parser('verify')
    pred=cmd.add_parser('predict')
    pred.add_argument('image',type=Path)
    pred.add_argument('output',type=Path)
    pred.add_argument('--grid',choices=(128,512),type=int,default=512)
    args=p.parse_args()
    if args.task=='verify':
        verify()
    else:
        if args.output.exists() or args.output.suffix.lower()!='.png':
            p.error('Supply a new PNG path')
        status,_,current,_=predict(s.read_rgb(args.image),[args.grid],s.runner(),load())
        mask=current[args.grid]
        with args.output.open('xb') as f:
            Image.fromarray(mask.astype('uint8')*255).save(f,format='PNG')
        print(json.dumps(dict(research=True,independent_validation=False,grid=args.grid,pixels=int(mask.sum()),**status)))
