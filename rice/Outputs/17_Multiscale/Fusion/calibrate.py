"""Train-only proposal budget and dev-aware margin safety checks."""
from samples import *
from margin import reject
from proposals import quality
from collections import Counter

def check():
    index={r["id"]:r for r in read(HERE.parent/"Training/logs/roster.csv")}
    rows=read(HERE/"margin_features.csv")
    counts=Counter()
    for row in rows:
        x={k:float(v) for k,v in row.items() if k not in ("id","source","role","kind") and v!=""}
        margin=bool(row["forest"] and reject(x))
        final=int(row["base"]) and (int(row["prior_veto"]) or margin)
        key=f'{row["role"]}_{row["kind"]}'
        counts[key+"_raw"]+=1
        counts[key+"_base"]+=int(row["base"])
        counts[key+"_forest"]+=int(row["prior_veto"])
        counts[key+"_joint"]+=int(final)
        if row["kind"] in ("Blast","approved"):
            assert not final
        row.update(margin=int(margin),final_veto=int(final))
    save("margin_checks.csv",rows)
    print(dict(counts))
    rows=read(HERE/"detail_candidates.csv")
    for r in rows:
        assert index[r["id"]]["role"]=="fit"
        x={k:float(v) for k,v in r.items() if k not in ("id","kind")}
        r["score"]=quality(x,"detail")
    for side in (128,512):
        group=[r for r in rows if int(r["side"])==side and r["kind"]=="Blast"]
        for cap in (1,2,3,4,6):
            n=hit=contact=0
            for uid in set(r["id"] for r in group):
                data=sorted((r for r in group if r["id"]==uid and r["score"] is not None),key=lambda r:-r["score"])[:cap]
                n+=len(data)
                hit+=sum(float(r["iou"])>=.5 for r in data)
                contact+=sum(float(r["iou"])>0 for r in data)
            print(side,"cap",cap,"added",n,"strict",hit,"overlap",contact)
    save("detail_rank.csv",rows)
if __name__=="__main__":
    check()
