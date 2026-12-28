"""Reconstruct approved baseline masks from roster positives and development images only."""
from pathlib import Path
import csv, hashlib, importlib.util, io, sys, zipfile
import numpy as np
from PIL import Image,ImageOps

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]
ROOT=OUT/'17_Multiscale'
TRAIN=ROOT/'Training'
def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def roster():
    ordered=rows(TRAIN/'logs/roster.csv')
    assert {r['role'] for r in ordered}=={'fit','dev'}
    return [r for r in ordered if r['role']=='dev' or r['kind']=='Blast']
def sources():
    # No evaluation paths are opened.
    data=rows(OUT/'04_Models/encoder/training.csv')
    data.extend(r for r in rows(OUT.parent/'RicePilot/Training/split.csv') if r['role']=='dev')
    healthy=rows(OUT/'15_Boundaries/Training/logs/healthy.csv')
    return {r['id']:r for r in data}, {r['id']:r for r in healthy}
def samples():
    refs,healthy=sources()
    with zipfile.ZipFile(Path.home()/'Downloads/Rice_handoff.zip') as z:
        for row in roster():
            uid=row['id']
            if uid in refs:
                src=refs[uid]
                raw=z.read('Rice_handoff/'+src['photo'])
            else:
                assert row['kind']=='Healthy'
                raw=(OUT/healthy[uid]['photo']).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==row['sha']
            im=ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB')
            y={}
            if row['kind']=='Blast':
                mask=Image.open(io.BytesIO(z.read('Rice_handoff/'+src['mask']))).convert('L')
                y={s:np.asarray(mask.resize((s,s),Image.Resampling.NEAREST))>127 for s in (128,512)}
            with np.load(TRAIN/f"cache/{int(row['index']):03d}.npz") as dt:
                a=dt['teacher'].copy()
                if y:
                    assert np.array_equal(y[512],dt['target'])
            yield row,im,a,y
def prepare():
    sys.path[:0]=[str(ROOT/'Fusion'),str(TRAIN)]
    import fusion, multiscale
    old=fusion.candidate
    old.torch.set_num_threads(2)
    spec=importlib.util.spec_from_file_location('joint_extra_veto',ROOT/'Blind/veto.py')
    veto=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(veto)
    dest=HERE/'cache'
    dest.mkdir(exist_ok=True)
    with old.torch.inference_mode():
        old.modules()
        cm,bm,mm=old.model('res256'),old.load_arm('B'),multiscale.load()
        for idx,(row,im,a,y) in enumerate(samples()):
            path=dest/f"{row['index']}.npz"
            if path.exists():continue
            c=old.forward(*cm[:2],old.inp(im,256)[None])[0,0].numpy()
            positive=fusion.screen_flags(im,a,c)['joint'] and not veto.reason(im,a,c)
            p,q=np.zeros((128,128),bool),np.zeros((512,512),bool)
            if positive:
                b=old.forward(*bm[:2],old.inp(im,512)[None])[0,0].numpy()
                m=multiscale.predict(im,a,c,mm)
                z=fusion.tiled(im) if fusion.high_detail(im) else None
                p,q=[fusion.variants(im,a,c,b,m,s,zoom=z)['joint'] for s in (128,512)]
                assert old.alert(p)
            np.savez_compressed(path,base128=p,base512=q,c=c)
            if idx%10==0:print(idx,row['role'],row['kind'],p.sum(),q.sum())
if __name__=='__main__':prepare()
