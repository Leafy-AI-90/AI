"""Development only. Fit and dev originals selected solely by native short side."""
from tile_consensus import *
import samples
from fusion import variants
import hashlib,time
sys.path.insert(0,str(MS/"Training"))
import multiscale as ms

@candidate.torch.inference_mode()
def generate():
    started=time.perf_counter()
    roster={r["id"]:r for r in samples.read(MS/"Training/logs/roster.csv")}
    with np.load(MS/"Fusion/training_views.npz") as data:
        refs={uid:t for uid,t in zip(data["ids"],zip(data["zoom"],data["context"],data["boundary"]))}
    def allow(r,p):
        row=roster[r["id"]]
        assert row["role"] in ("fit","dev") and row["sha"]==r["sha"]
        return min(int(row["width"]),int(row["height"]))>=MIN_SIDE
    model=ms.load()
    for r,im,a,y in samples.training(allow):
        row=roster[r["id"]]
        i=int(row["index"])
        path=HERE/"cache"/f"{i:03d}.npz"
        if path.exists():continue
        assert im.size==(int(row["width"]),int(row["height"]))
        im=im.convert("RGB")
        t=time.perf_counter()
        if r["id"] in refs:
            zoom,c,b=refs[r["id"]]
        else:
            _,c,b=candidate.evidence(im)
            zoom=None
        first,other=grids(im,zoom)
        sec=time.perf_counter()-t
        m=ms.predict(im,a,c,model)
        base128,base512=[variants(im,a,c,b,m,side=side,zoom=first)["joint"] for side in (128,512)]
        target=np.load(MS/"Training/cache"/f"{i:03d}.npz")["target"]
        rgb=np.array(im.resize((512,512),Image.Resampling.BICUBIC))
        np.savez_compressed(path,first=first,other=other,base128=base128,base512=base512,target=target,rgb=rgb,seconds=sec)
        print(i,r["kind"],row["role"],int(base128.sum()),round(sec,3),round(time.perf_counter()-started,1),flush=True)
if __name__=="__main__":
    (HERE/"cache").mkdir(exist_ok=True)
    generate()

