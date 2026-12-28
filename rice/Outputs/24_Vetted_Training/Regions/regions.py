"""Postprocess the review queue only. Keep complete 128-grid trigger components."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from safetensors.torch import load_file
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=ROOT.parent
sys.path.insert(0,str(ROOT/'Edge'))
from edge_model import vector,margin
from verifier import proposals,expand,rgb256,features,scores,read,save,sha

def descriptor(rgb,m):
    q,v=vector(rgb,m)
    # Edge-like with little warm pigment. Protect pale lesions lacking
    # both dark and pigmented material inside the suspected edge.
    eligible=margin(q) and (q['dark']>=.03 or q['brown']>=.02)
    return eligible,np.r_[v,features(rgb,m)]

def load():
    lock=json.loads((HERE/'locked.json').read_text())
    for path,h in lock['sha256'].items():
        if sha(HERE/path)!=h:raise ValueError('Mismatch: '+path)
    return load_file(str(HERE/'weights.safetensors')),lock['threshold']

def reasons(eligible,values,threshold):
    if not len(values):return []
    if not np.isfinite(values).all():return ['invalid']*len(values)
    decisions=['protected' if not ok else 'score' if p>=threshold else 'suppress'
               for ok,p in zip(eligible,values,strict=True)]
    if all(t=='suppress' for t in decisions):decisions[int(np.argmax(values))]='retain_last'
    return decisions

def apply(im,raw,params):
    weights,threshold=params
    masks=proposals(raw)
    if not masks:raise ValueError('Expected a previously flagged trigger')
    rgb=rgb256(im)
    ok,x=zip(*(descriptor(rgb,expand(m)) for m in masks))
    vals=scores(weights,torch.from_numpy(np.stack(x))).tolist()
    why=reasons(ok,vals,threshold)
    rows=[dict(ordinal=j+1,area=int(m.sum()),score=p,eligible=int(b),reason=w,keep=int(w!='suppress'))
          for j,(m,p,b,w) in enumerate(zip(masks,vals,ok,why,strict=True))]
    assert any(r['keep'] for r in rows)
    return masks,rows

def runner():
    sys.path.insert(0,str(OUT/'21_Joint_Challenge/Benchmark'))
    import control21
    return control21

@torch.inference_mode()
def export():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    if args.output.exists() or args.output.suffix.lower()!='.png':parser.error('Specify an unused PNG path')
    from PIL import Image
    params=load()
    old=runner()
    fusion,_=old.s.runner()
    im=old.s.read_rgb(args.image)
    a,c,_=fusion.candidate.evidence(im)
    active=bool(fusion.screen_flags(im,a,c)['joint'] and not old.ref.gate(im,a,c))
    alerts=np.zeros((128,128),np.uint8)
    rows=[]
    if active:
        masks,rows=apply(im,fusion.candidate.filtered(a,c,im,128)[0],params)
        for m,r in zip(masks,rows,strict=True):
            if r['keep']:alerts[m]=255
    assert active==bool(alerts.any())
    with args.output.open('xb') as f:Image.fromarray(alerts).save(f,format='PNG')
    print(json.dumps(dict(kind='review_alerts_128',joint_veto=active,components=rows)))
if __name__=='__main__':export()
