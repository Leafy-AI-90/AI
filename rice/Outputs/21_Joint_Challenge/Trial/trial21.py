"""Optional native, single-image Joint_veto research extensions."""
from pathlib import Path
from functools import lru_cache
import sys, argparse, importlib.util, json, hashlib
import numpy as np
HERE = Path(__file__).resolve().parent
ROUND = HERE.parent
sys.path.insert(0, str(ROUND.parent/'17_Multiscale/Blind/Benchmark'))
import live_extra as jv
jv.old.torch.set_num_threads(2)
MODES = ('baseline','tile','persistence','both')
FROZEN = {
    'tile': ('Tile/tile_consensus.py','6e21fdbc27404e9f87746beb98ef85d4f82cb311a536a7db4e4f6c635a699359'),
    'persistence': ('Persistence/persistence.py','7e554b9f3fce7f8cc83cc578cfeddd8d2e891ead84e4d868a84c9d2d22444475')}

@lru_cache(maxsize=2)
def module(key):
    fname, digest = FROZEN[key]
    path = ROUND/fname
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('Unexpected module hash for '+key)
    spec = importlib.util.spec_from_file_location('frozen21_'+key, path)
    instance = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(instance)
    return instance

@jv.old.torch.inference_mode()
def evaluate(im, modes):
    """All returned masks are bool. Only a positive baseline may trigger a module."""
    if not modes or any(k not in MODES for k in modes):
        raise ValueError('Unrecognized mode')
    net, extra = jv.fixed()
    a,c,b = jv.old.evidence(im)
    joint = bool(jv.fusion.screen_flags(im,a,c,b,None)['joint'])
    reason = extra.reason(im,a,c) if joint else ''
    if joint and bool(reason) != bool(extra.veto(im,a,c,None,None)):
        raise ArithmeticError('Prior veto mismatch')
    active = joint and not reason
    m = None if reason else jv.ms.predict(im,a,c,net)
    zoom = jv.fusion.tiled(im) if active and min(im.size)>=1024 else None
    base = {n: np.zeros((n,n),bool) if reason else
            jv.fusion.variants(im,a,c,b,m,side=n,zoom=zoom)['joint'] for n in (128,512)}
    if bool(jv.old.alert(base[128])) != active:
        raise ArithmeticError('Joint_veto alert mismatch')
    result = {}
    for mode in modes:
        masks = base
        tile_reason = 'off'
        repeat = None
        if mode in ('persistence','both') and active:
            repeat = module('persistence').assess(im,a)
        veto = bool(repeat and repeat['veto'])
        if veto:
            masks = {n: np.zeros_like(base[n]) for n in base}
        if mode in ('tile','both'):
            tile_reason = 'veto' if veto else 'inactive'
            if active and not veto:
                # For short sides 896-1023, refine computes the 1024 view itself.
                tile = module('tile').refine(im,a,c,b,m,base[128].copy(),base[512].copy(),zoom=zoom)
                tile_reason = tile['reason']
                masks = {n: tile['mask'+str(n)] for n in base}
                if any(np.any(base[n] & ~masks[n]) for n in base):
                    raise ArithmeticError('Tile removed a previous pixel')
        alert = bool(jv.old.alert(masks[128]))
        if alert != (active and not veto):
            raise ArithmeticError('Trial alert mismatch')
        info = dict(mode=mode, research=True, decode='native', baselineAlert=active,
                    baselineVeto=reason or None, persistence=repeat, veto=veto,
                    tile=tile_reason, alert=alert,
                    delta={n:int(masks[n].sum())-int(base[n].sum()) for n in base})
        result[mode] = masks, info
    return result

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('photo',type=Path)
    ap.add_argument('target',type=Path)
    ap.add_argument('--mode',required=True,choices=MODES)
    ap.add_argument('--grid',type=int,choices=(128,512),default=512)
    args = ap.parse_args()
    if args.target.exists() or args.target.suffix.lower()!='.png':
        ap.error('Provide a new PNG path in an existing folder')
    masks,info = evaluate(jv.read_rgb(args.photo),[args.mode])[args.mode]
    mask = masks[args.grid]
    with args.target.open('xb') as f:
        jv.Image.fromarray(mask.astype('uint8')*255).save(f,format='PNG')
    print(json.dumps(dict(**info,grid=args.grid,pixels=int(mask.sum()))))

if __name__=='__main__':
    main()
