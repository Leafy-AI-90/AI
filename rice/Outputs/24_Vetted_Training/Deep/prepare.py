"""Generate context probabilities for fit-only positives from native RGB."""
import io, hashlib, csv, json
from pathlib import Path
from zipfile import ZipFile
from PIL import Image, ImageOps
import torch
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]
STUDY=OUT/'17_Multiscale'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def positives():
    return [r for r in read(STUDY/'Training/logs/roster.csv') if r['role']=='fit' and r['kind'] in ('Blast','approved')]

@torch.inference_mode()
def main():
    if (HERE/'locked.json').exists():raise FileExistsError('Locked')
    from eval_fixed import model,forward,inp
    sys.path.insert(0,str(OUT/"11_Suppression/Engine"))
    from infer import filtered
    torch.set_num_threads(3)
    teacher=model('res256')
    training={r['id']:r['photo'] for r in read(OUT/'04_Models/encoder/training.csv') if r['role']=='fit'}
    reviewed={r['id']:r['photo'] for r in read(OUT/'10_Round2/approved.csv')}
    rows=positives()
    assert len(rows)==164
    maps=[];rgb=[];raw=[]
    with ZipFile(Path.home()/'Downloads/Rice_handoff.zip') as z:
        for i,r in enumerate(rows):
            uid=r['id']
            data=(OUT/reviewed[uid]).read_bytes() if uid in reviewed else z.read('Rice_handoff/'+training[uid])
            assert hashlib.sha256(data).hexdigest()==r['sha']
            with Image.open(io.BytesIO(data)) as source: im=ImageOps.exif_transpose(source).convert('RGB')
            c=forward(*teacher[:2],inp(im,256)[None])[0,0].numpy()
            with np.load(STUDY/f"Training/cache/{int(r['index']):03}.npz") as q: a=q['teacher']
            raw.append(filtered(a,c,im,128)[0])
            maps.append(c)
            rgb.append(np.array(im.resize((512,512), Image.Resampling.BICUBIC)))
            if i%20==0:print(i,uid)
    np.savez(HERE/'fit.npz',ids=[r['id'] for r in rows],c=maps,mask=raw,rgb=rgb)
if __name__=='__main__':
    import sys
    sys.path.insert(0,str(OUT/'11_Suppression/Engine'))
    main()

