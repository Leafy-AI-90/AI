"""Check training-photo CLI masks against independently cached native views."""
from pathlib import Path
import sys
import json
import numpy as np
from PIL import Image
folder=Path(__file__).resolve().parent
here=folder.parent
sys.path[:0]=[str(here),str(here.parent/"Training")]
import multiscale
from samples import sha,training
from fusion import variants,screen_flags,candidate

def check():
    lock=json.loads((here/"frozen.json").read_text())
    for name,digest in lock["sha256"].items():
        assert sha(here/name)==digest
    model=multiscale.load()
    rows=[]
    for uid in ("Rifat0219","Rifat0001"):
        test(uid,model,rows)
    (folder/"parity.json").write_text(json.dumps(rows,indent=2))
    print(rows)

def test(uid,model,rows):
    r,im,a,y=next(training(lambda r,p:r["id"]==uid))
    im=im.convert("RGB")
    with np.load(here/"training_views.npz") as data:
        i=list(data["ids"]).index(r["id"])
        c=data["context"][i]
        b=data["boundary"][i]
        z=data["zoom"][i]
    m=multiscale.predict(im,a,c,model)
    for grid in (128,512):
        masks=variants(im,a,c,b,m,grid,z)
        live=np.asarray(Image.open(folder/f"{uid}_{grid}.png"))>127
        stats=json.loads((folder/f"{uid}_{grid}.json").read_text())
        assert bool(screen_flags(im,a,c,b,m)["joint"])==stats["alert"]
        assert np.array_equal(live,masks["joint"])
        assert live.sum()==stats["pixels"]
        rows.append(dict(grid=grid,matched=True,id=r["id"],alert=stats["alert"],pixels=int(live.sum()),
                         changed_from_separate=int((live!=masks["separate"]).sum())))
if __name__=="__main__":
    check()
