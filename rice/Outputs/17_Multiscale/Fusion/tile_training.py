"""Collect native-detail evidence for training positives only."""
from samples import *
from tiles import candidate,tiled,high_detail
import time

@candidate.torch.inference_mode()
def generate():
    candidate.torch.set_num_threads(3)
    st=time.monotonic()
    C=candidate.model("res256")
    B=candidate.load_arm("B")
    eligible={r["id"] for r in read(HERE/"training_axes.csv") if int(r["high"])}
    zoom=[]
    rows=[]
    for r,im,a,y in training(lambda r,p:r["id"] in eligible):
        assert high_detail(im)
        im=im.convert("RGB")
        p=tiled(im)
        c=candidate.forward(*C[:2],candidate.inp(im,256)[None])[0,0].numpy()
        b=candidate.forward(*B,candidate.inp(im,512)[None])[0,0].numpy()
        zoom.append((p,c,b))
        rows.append(dict(id=r["id"],kind=r["kind"],elapsed=round(time.monotonic()-st,2)))
        print(rows[-1],flush=True)
    save("tiling.csv",rows)
    z,c,b=map(np.stack,zip(*zoom))
    np.savez_compressed(HERE/"training_views.npz",zoom=z,context=c,boundary=b,ids=[r["id"] for r in rows])

if __name__=="__main__":
    generate()
