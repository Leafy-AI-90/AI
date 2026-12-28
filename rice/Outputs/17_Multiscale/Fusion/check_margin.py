"""Measure training/development cues at fixed raw A alerts only."""
from samples import *
from tiles import candidate
from margin import evidence,forest
import time


@candidate.torch.inference_mode()
def generate():
    candidate.torch.set_num_threads(3)
    cmodel=candidate.model("res256")
    idx={r["id"]:r for r in read(HERE.parent/"Training/logs/roster.csv")}
    rows=[]; cache=[]
    start=time.monotonic()
    def alert(r,p):
        return forest.components(forest.project(p))[1].max()>=8
    def add(r,im,a,c):
        x=evidence(im,a,c)
        uid=r["id"]
        m=idx[uid]
        original=candidate.filtered(a,c,im,128)[0]
        keep=bool(candidate.alert(original))
        old=forest.veto(im,a,c,base=original)
        if x is None:
            x=dict.fromkeys("peak largest area forest bg margin rim leaf red shadow local context".split(),"")
        rows.append(dict(id=uid,kind=m["kind"],role=m["role"],source=m["source"],base=int(keep),
            prior_veto=int(old),**x))
        cache.append(c)
    for r,im,a,y in training(alert):
        im=im.convert("RGB")
        c=candidate.forward(*cmodel[:2],candidate.inp(im,256)[None])[0,0].numpy()
        add(r,im,a,c)
        if len(rows)%50==0:
            print(len(rows),time.monotonic()-start,flush=True)
    sys.path.insert(0,str(OUT/"15_Boundaries/Refinement"))
    from dev_data import dev
    for r,im,a,c,y in dev():
        if alert(r,a):
            add(r,im,a,c)
    save("margin_features.csv",rows)
    np.savez_compressed(HERE/"context.npz",ids=[r["id"] for r in rows],c=np.stack(cache))
    for r in rows:
        if r["forest"]!="" and (r["bg"]>0 or r["margin"]>.1):
            print(" ".join(str(round(v,3)) if isinstance(v,float) else str(v) for v in r.values()))

if __name__=="__main__":
    generate()
