"""End-to-end replay on the 68 development photos and lock for scoring."""
from samples import *
from fusion import candidate,variants,screen_flags,MODES
from instances import separated
from collections import Counter
import time
sys.path.insert(0,str(OUT/"15_Boundaries/Refinement"))
from dev_data import dev,score
TRAIN=HERE.parent/"Training"


def images(roster):
    for r,im,a,y in training(lambda r,p:r["id"] in roster):
        if r["kind"]=="Blast":
            # PS26 and PS41 have their own native reference masks.
            d=next(q for q in read(OUT/"04_Models/encoder/training.csv") if q["id"]==r["id"])
            with zipfile.ZipFile(Path.home()/"Downloads/Rice_handoff.zip") as z:
                mask=Image.open(io.BytesIO(z.read("Rice_handoff/"+d["mask"]))).convert("L")
                y={s:np.asarray(mask.resize((s,s),Image.Resampling.NEAREST))>127 for s in (128,512)}
        else:
            y=None
        yield r["id"],im.convert("RGB"),a,y
    for r,im,a,c,y in dev():
        yield r["id"],im,a,y if r["label"]=="Blast" else None


@candidate.torch.inference_mode()
def run():
    start=time.monotonic()
    candidate.torch.set_num_threads(3)
    meta=json.loads((TRAIN/"locked.json").read_text())
    assert meta["hash"]==sha(TRAIN/"model.safetensors")
    order=read(TRAIN/"logs/dev.csv")
    new=np.load(TRAIN/"cache/dev_predictions.npy",mmap_mode="r")
    assert len(order)==len(new)==68
    info={r["id"]:r for r in order}
    learned=dict(zip(info,new,strict=True))
    _,adjust=candidate.modules()
    cmodel=candidate.model("res256")
    bmodel=candidate.load_arm("B")
    records=[]
    totals=Counter()
    updated=Counter()
    for uid,im,a,y in images(info):
        kind=info[uid]["kind"]
        c=candidate.forward(*cmodel[:2],candidate.inp(im,256)[None])[0,0].numpy()
        m=learned[uid]
        flags=screen_flags(im,a,c,None,m)
        if y is None:
            b=a
        else:
            b=candidate.forward(*bmodel,candidate.inp(im,512)[None])[0,0].numpy()
        s128=candidate.filtered(a,c,im,128)[0]
        for name,flag in flags.items():
            totals[kind+"_"+name]+=int(flag)
        if y is None:
            continue
        for side in (128,512):
            base=candidate.filtered(a,c,im,side)[0]
            old=adjust(im,a,c,b,side,base.copy())
            pred=variants(im,a,c,b,m,side)
            if side==128:
                assert {k:bool(candidate.alert(p)) for k,p in pred.items()}==flags
            seen={}
            for name,p in dict(base=base,combined=old,**pred).items():
                if name not in ("base","combined"):
                    assert separated(base,p)
                key=p.tobytes()
                if key not in seen:
                    seen[key]=score(y[side],p)
                stats,hit,small=seen[key]
                if name=="base":
                    prior=hit
                if name=="combined":
                    independent=hit
                row=dict(id=uid,side=side,mode=name,**stats,lost_A=len(prior-hit),
                         lost_combined=len(independent-hit) if name!="base" else "",
                         changed_from_A=int(np.count_nonzero(base!=p)))
                records.append(row)
                if name=="joint":
                    updated[f"{side}_lost_A"]+=len(prior-hit)
                    updated[f"{side}_lost_combined"]+=len(independent-hit)
                    updated[f"{side}_small"]+=len(hit&small)
                    updated[f"{side}_hits"]+=len(hit)
    assert len(records)==15*2*8
    save("development.csv",records)
    print(dict(updated),dict(totals),time.monotonic()-start,flush=True)
    (HERE/"development.json").write_text(json.dumps(dict(seconds=time.monotonic()-start,counts=updated,flags=totals),indent=2))

if __name__=="__main__":run()
