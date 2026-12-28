"""Post hoc development only. Three frozen verifiers must all veto a prior alert."""
from pathlib import Path
import sys,importlib.util,json,csv,argparse,hashlib
from PIL import Image
import numpy as np,torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=ROOT.parent
sys.path.insert(0,str(OUT/'21_Joint_Challenge/Benchmark'))
from control21 import s,ref

LOCKS={'Training':'2e31e2b890b3f0cf77623ec7e11a0f24fcbf57fcfc3a17e0183e5b8a43c9034a',
       'Global':'623115c270828613f007a629780ad773234e09a106f3bf3dd8cc1c160827b237',
       'Deep':'a506f56d55885bae466ce110f8b129787576bdda567487e2f43de201537004da'}

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,rows):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
def load():
    params={}
    for name,key in LOCKS.items():
        folder=ROOT/name
        assert sha(folder/'locked.json')==key
        manifest=json.loads((folder/'locked.json').read_text())
        assert manifest['base']=='joint_veto'
        for path,h in manifest['sha256'].items():
            if path.endswith(('.py','.safetensors','.npz','.json')):
                assert sha(folder/path)==h,path
        previous=sys.modules.get('prepare')
        try:
            if (folder/'prepare.py').exists():
                sys.modules['prepare']=module('prepare',folder/'prepare.py')
            verifier=module(name+'_verifier',folder/'verifier.py')
        finally:
            if previous is None:sys.modules.pop('prepare',None)
            else:sys.modules['prepare']=previous
        assert verifier.HERE==folder
        params[name]=(verifier,verifier.load())
    return s.runner(),params
def unanimous(reasons):
    assert set(reasons)==set(LOCKS)
    return all(r=='veto' for r in reasons.values())

@torch.inference_mode()
def predict(im,state,grids=(128,512)):
    (fusion,net),params=state
    a,c,b=fusion.candidate.evidence(im)
    raw=fusion.candidate.filtered(a,c,im,128)[0]
    joint=bool(fusion.screen_flags(im,a,c)['joint'])
    old_veto=joint and ref.gate(im,a,c)
    base=joint and not old_veto
    votes={}
    for name,(verifier,weights) in params.items():
        reason,values=verifier.assess(im,a,c,raw,weights) if base else ('inactive',[])
        votes[name]=dict(reason=reason,scores=values,threshold=weights[1])
    veto=unanimous({k:v['reason'] for k,v in votes.items()})
    if old_veto or veto:
        masks={n:np.zeros((n,n),bool) for n in grids}
    else:
        m=s.new_map(im,a,c,net)
        masks={n:fusion.variants(im,a,c,b,m,side=n)['joint'] for n in grids}
    if 128 in masks:assert s.flag(masks[128])==int(base and not veto)
    return masks,dict(post_hoc_development_only=True,joint_veto=base,alert=base and not veto,votes=votes)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('photo',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--grid',choices=[128,512],type=int,default=512)
    args=p.parse_args()
    if args.output.suffix.lower()!='.png' or args.output.exists():p.error('Specify a fresh PNG path')
    masks,info=predict(s.read_rgb(args.photo),load(),[args.grid])
    with args.output.open('xb') as f:Image.fromarray(masks[args.grid].astype('uint8')*255).save(f,format='PNG')
    print(json.dumps(info))
