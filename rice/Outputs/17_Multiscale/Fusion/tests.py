"""Synthetic topology and decision invariants, plus frozen training alert safety."""
from samples import *
from instances import separate,separated
from proposals import attach
from fusion import candidate,variants,screen_flags,MODES
from tiles import high_detail
from collections import Counter


def synthetic():
    rng=np.random.default_rng(1706)
    for side in (128,512):
        seed=np.zeros((side,side),bool)
        seed[10:15,10:15]=True
        seed[10:15,18:23]=True
        merged=seed.copy()
        merged[12,15:18]=True
        answer=separate(seed,merged)
        assert np.array_equal(answer,seed)
        assert not separated(seed,merged) and separated(seed,answer)
        one=seed.copy()
        one[12,15]=True
        assert np.array_equal(separate(seed,one),one)
        touching=[(1.,(slice(15,18),slice(15,18)),np.ones((3,3),bool))]
        assert np.array_equal(attach(seed,touching,1),seed)
        for _ in range(20):
            s=rng.random((64,64))<.008
            s=__import__('scipy').ndimage.binary_dilation(s,N)
            larger=__import__('scipy').ndimage.binary_dilation(s,N,iterations=3)
            split=separate(s,larger)
            assert separated(s,split) and not (s&~split).any()
    empty=np.zeros((512,512),np.float32)
    half=np.zeros((256,256),np.float32)
    im=Image.new("RGB",(1024,1024),(32,115,46))
    assert high_detail(im) and not high_detail(im.resize((1023,1024)))
    assert not any(screen_flags(im,empty,half).values())
    assert not any(x.any() for x in variants(im,empty,half,empty,empty).values())
    # New isolated signal, one old alert, and an adjacent suggestion.
    a=empty.copy()
    a[40:80,40:80]=.9999
    a[240:252,240:252]=.40
    zoom=empty.copy()
    zoom[240:252,240:252]=.9999
    zoom[80:90,80:90]=.9999
    half[118:128,118:128]=.995
    im.paste((161,55,25),(480,480,504,504))
    im.paste((156,63,20),(80,80,160,160))
    for n in (128,512):
        result=variants(im,a,half,a,zoom,n,zoom)
        print(n,{k:v.sum() for k,v in result.items()},flush=True)
        assert result["detail"].sum()>result["separate"].sum()
        assert result["learned"].sum()>result["separate"].sum()
        assert set(result)==set(MODES)
        if n==128:
            assert {k:bool(candidate.alert(x)) for k,x in result.items()}==screen_flags(im,a,half)
    print("Synthetic separation, growth, isolation and screening tests passed",flush=True)


def check():
    synthetic()
    rows={r["id"]:r for r in read(HERE/"margin_checks.csv")}
    with np.load(HERE/"context.npz") as data:
        contexts=dict(zip(data["ids"],data["c"],strict=True))
    counts=Counter()
    def test(r,im,a):
        uid=r["id"]
        row=rows[uid]
        flags=screen_flags(im,a,contexts[uid])
        reference=bool(int(row["base"]))
        expected=reference and not int(row["final_veto"])
        assert flags["joint"]==flags["margin"]==expected
        assert all(flags[k]==reference for k in ("separate","detail","learned","fusion"))
        counts[row["role"]]+=1
    for r,im,a,_ in training(lambda r,p:r["id"] in rows):
        test(r,im.convert("RGB"),a)
    sys.path.insert(0,str(OUT/"15_Boundaries/Refinement"))
    from dev_data import dev
    for r,im,a,c,y in dev():
        if r["id"] in rows:
            test(r,im,a)
    assert sum(counts.values())==len(rows)==227
    print(counts)
    (HERE/"smoke.json").write_text(json.dumps(dict(synthetic=True,raw_replay=dict(counts)),indent=2))

if __name__=="__main__":
    check()
