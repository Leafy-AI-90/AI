"""Read-only independent release checks. Run from Outputs/14_Encoder using project Python."""
import csv, io, json, random, zipfile
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment

def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def metadata(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()

T = Path("Training")
B = Path("Benchmark")
H = Path("Healthy")
A = Path("../12_Augmentation/Training/A")
arms = {"A": A, "FT": T, "control": T/"control", "FTplus": T/"FTplus", "controlplus": T/"controlplus"}
splits = read("../../RicePilot/Training/split.csv")
masks = [r for r in splits if r["role"] in ("primary","challenge","external")]
screen = read("../09_Reviewed/Benchmark/res512_screen.csv")
external = read("../12_Augmentation/Healthy/validation.csv")
archive = zipfile.ZipFile(Path.home()/"Downloads/Rice_handoff.zip")
def source(name):
    return archive.read("Rice_handoff/"+name)

def inputs():
    fit = read("../04_Models/encoder/training.csv")
    approved = read("../10_Round2/approved.csv")
    previous = read("../12_Augmentation/Healthy/train.csv")
    more, field = read(H/"train.csv"), read(H/"train_extra.csv")
    assert list(map(len, (fit,approved,previous,more,field))) == [164,95,132,54,32]
    assert fit[:140] == [r for r in splits if r["role"]=="fit"]
    assert all(r["original"]=="train" for r in fit)
    assert not {r["group"] for r in fit} & {r["group"] for r in splits if r["role"]!="fit"}
    for manifest, decisions, keep in [(more,"decisions.csv","include"),(field,"extra_decisions.csv","selected")]:
        chosen = [r for r in read(H/decisions) if r["decision"]==keep]
        assert {r["sha256"] for r in chosen} == {r["sha256"] for r in manifest}
        assert len({r["group"] for r in chosen}) == len(manifest)
    eligible = set((H/"AACS/train.txt").read_text(encoding="utf-8-sig").splitlines())
    assert all(Path(r["photo"]).stem in eligible and not Path(r["photo"]).name.startswith("aug_") for r in field)
    for r in fit:
        assert sha256(source(r["photo"])).hexdigest() == r["sha"]
    for r in approved:
        for k in ("photo","mask","clear"):
            assert sha(Path("..")/r[k]) == r[("image" if k=="photo" else k)+"_sha256"]
    healthy = previous+more+field
    assert all(sha(Path("..")/r["photo"])==r["sha256"] for r in healthy)
    expected = [(r["id"], r["sha"]) for r in fit]+[(r["id"], r["image_sha256"]) for r in approved]+[(r["id"], r["sha256"]) for r in healthy]
    assert len({k for k,_ in expected})==477
    assert [(r["id"],r["sha"]) for r in read(T/"logs/train.csv")] == expected[:445]
    sealed = list(csv.DictReader(io.StringIO(source("external/masks.csv").decode("utf-8-sig"))))
    photos = {r["id"]:r["sha256"] for r in read("../02_Sources/JournalData/images.csv")}
    groups = [{h for _,h in expected}, {r["sha"] for r in splits if r["role"]=="dev"},
              {r["sha"] for r in masks}, {r["sha"] for r in splits if r["role"]=="hold"},
              {r["image_sha256"] for r in sealed if r["split"]=="test"},
              {photos[r["id"]] for r in screen},
              {r["sha256"] for r in read("../12_Augmentation/Healthy/validation_all_unique.csv")}]
    assert list(map(len,groups))==[477,30,48,10,22,894,86]
    assert len(set.union(*groups))==1567
    assert len(external)==23 and {r["sha256"] for r in external} <= groups[-1]
    print("All splits separate by SHA-256, 1567 unique files")
    return expected

def tensors(path):
    data = path.read_bytes()
    offset = 8+int.from_bytes(data[:8],"little")
    table = json.loads(data[8:offset])
    values = {}
    for k,entry in table.items():
        if k=="__metadata__":
            continue
        assert entry["dtype"]=="F32"
        lo,hi = entry["data_offsets"]
        values[k] = np.frombuffer(data,dtype="<f4",count=(hi-lo)//4,offset=offset+lo)
    return values

def stages(now, then, ft):
    assert now.keys()==then.keys()
    deltas = [[] for _ in range(5)]
    for k,x in now.items():
        stage = 4 if k.startswith("head.") else int(k.split(".")[3])
        delta = float(np.max(np.abs(x-then[k])))
        assert np.isfinite(delta)
        deltas[stage].append(delta)
    maxima = [max(v) for v in deltas]
    assert all((x>0)==ft for x in maxima[:4]) and maxima[4]>0
    return [sum(x>0 for x in v) for v in deltas],maxima

def training(tag,expected):
    d = arms[tag]
    extra = tag.endswith("plus")
    ft = tag.startswith("FT")
    epochs,seed,n = (1,2407,477) if extra else (3,1407,445)
    cfg = metadata(d/"settings.json")
    lock = metadata(d/"locked.json")
    parent = arms[tag[:-4]] if extra else A
    reference = parent/"model.safetensors"
    assert cfg["baseline_sha"]==sha(A/"model.safetensors")== "d5a9ea6de129ed2dd49ee693f14c9cdab7d0ee26bfa0a92813763df9ef3f8014"
    assert lock["initial"]==sha(reference)
    assert cfg["seed"]==seed and cfg["epochs"]==epochs
    assert cfg["trainable"]==(3346288 if ft else 26896)
    assert cfg["stage_and_head_rates"]==([4e-7,7e-7,1e-6,1.5e-6] if ft else [0]*4)+[1.5e-5]
    manifest = (d if extra else T)/"logs/train.csv"
    assert cfg["input_manifest_sha"]==sha(manifest)
    assert cfg["new_data_sha"]==sha(H/("train_extra.csv" if extra else "train.csv"))
    train = read(manifest)
    assert [(r["id"],r["sha"]) for r in train]==expected[:n]
    by_id = {r["id"]:i for i,r in enumerate(train)}
    assert Counter(r["kind"] for r in train)==dict(Blast=71,Brownspot=93,approved=95,Healthy=n-259)
    exposure = d/"logs/exposures.csv"
    views = read(exposure)
    assert len(views)==n*epochs==lock["total_exposures"]
    if not ft:
        assert sha(exposure)==sha((T/"FTplus" if extra else T)/"logs/exposures.csv")
    for ep in range(1,epochs+1):
        group = [r for r in views if int(r["epoch"])==ep]
        assert {r["id"] for r in group}==set(by_id)
        assert {int(r["step"]) for r in group}==set(range(1+33*(ep-1),1+33*ep))
        for r in group:
            i = by_id[r["id"]]
            assert train[i]["kind"]==r["kind"]
            rng = random.Random(seed+ep*100000+i)
            assert (rng.randrange(4),rng.randrange(2))==(int(r["rot90"]),int(r["flip"]))
            is_h = i>=259
            size = rng.randint(434,512) if is_h else 512
            xy = [rng.randint(0,512-size) for _ in range(2)] if is_h else [0,0]
            assert [size]+xy==[int(r[k]) for k in ("span","left","top")]
            gain = rng.uniform(.87,1.13) if is_h else rng.uniform(.95,1.05)
            gamma = rng.uniform(.88,1.12) if is_h else rng.uniform(.96,1.04)
            rgb = [rng.uniform(.945,1.055) if is_h else rng.uniform(.98,1.02) for _ in range(3)]
            assert (gain,gamma,rgb,int(is_h and rng.random()<.15))==(float(r["gain"]),float(r["gamma"]),json.loads(r["rgb"]),int(r["blur"]))
    hist = read(d/"logs/history.csv")
    assert len(hist)==epochs
    initial = prev = tensors(reference)
    for ep,r in enumerate(hist,1):
        assert ep==int(r["epoch"]) and int(r["total_small"])==21 and float(r["threshold"])==.9
        score = float(r["iou"])-.5*float(r["brown"])+.15*int(r["small"])/21-.2*int(r["lost_alerts"])/13-.1*int(r["lost_small"])/9
        assert abs(score-float(r["score"]))<1e-9
        checkpoint = d/"epochs"/f"epoch_{ep:02}.safetensors"
        assert sha(checkpoint)==r["hash"]
        now = tensors(checkpoint)
        changes,_ = stages(now,prev,ft)
        stages(now,initial,ft)
        print(tag,ep,"tensors changed from preceding epoch",changes)
        prev = now
    best = max(hist,key=lambda r:float(r["score"]))
    assert int(best["epoch"])==lock["epoch"] and best["hash"]==lock["hash"]==sha(d/"model.safetensors")
    count,delta = stages(tensors(d/"model.safetensors"),initial,ft)
    assert count==lock["changed_tensors"] and delta==lock["encoder_stage_changes"]+[lock["head_change"]]
    print(tag,"selected",lock["epoch"],"score",best["score"],"max changes",delta,"distinct transforms",len({r["pixel_hash"] for r in views}))

def components(mask):
    labs,_ = label(mask,np.ones((3,3),bool))
    return labs,np.bincount(labs.ravel())[1:]

def evaluate(tags):
    photos = {r["id"]:r["source_label"] for r in screen}
    previous = {r["id"]:int(r["flag"]) for r in read("../11_Suppression/Benchmark/per_screen.csv") if r["method"]=="bright_union_debris"}
    assert len(photos)==894 and previous.keys()==photos.keys()
    base_masks, truths, prior_hits = {}, {}, {}
    ids = [r["id"] for r in masks]
    for n in (128,512):
        ref = np.load(f"../11_Suppression/Benchmark/bright_union_debris_{n}.npz")
        assert list(ref["ids"])==ids
        base_masks[n] = ref["pred"]
        truths[n] = []
        for row in masks:
            image = Image.open(io.BytesIO(source(row["mask"]))).convert("L")
            y = np.asarray(image.resize((n,n), Image.Resampling.NEAREST))>127
            truths[n].append((y,*components(y)))
    all_rows = []
    for tag in tags:
        folder = B/tag
        weight = T/"control/epochs/epoch_02.safetensors" if tag=="control2" else arms[tag]/"model.safetensors"
        for group,keys in [("benchmark",ids),("screen",list(photos))]:
            path = Path(f"Maps/{tag}_{group}.npy")
            data = metadata(path.with_suffix(".json"))
            assert data["ids"]==keys and data["hash"]==sha(weight)
            assert data["map_sha"]==sha(path)
        maps = np.load(path,mmap_mode="r")
        flags = read(folder/"screen.csv")
        targets = read(folder/"regions.csv")
        for row in sorted(read(folder/"comparison.csv"),key=lambda r:r["model"]):
            name = row["model"]
            mode = name[len(tag)+1:]
            records = [r for r in flags if r["model"]==name]
            assert [r["id"] for r in records]==list(photos)
            for i,r in enumerate(records):
                assert r["label"]==photos[r["id"]] and int(r["previous"])==previous[r["id"]]
                assert int(r["flag"])==int(int(r["largest"])>=8)
                if mode=="raw":
                    assert components(maps[i]>=.90)[1].max(initial=0)==int(r["largest"])
            check = {}
            for lab in ("Blast","Healthy"):
                prior = {k for k,v in previous.items() if photos[k]==lab and v}
                hit = {r["id"] for r in records if r["label"]==lab and int(r["flag"])}
                check[lab.lower()] = len(hit)
                check[lab.lower()+"_lost"] = len(prior-hit)
                check[lab.lower()+"_added"] = len(hit-prior)
            changes = []
            for n in (128,512):
                z = np.load(folder/f"{mode}_{n}.npz")
                p = z["pred"]
                assert list(z["ids"])==ids and p.shape==(48,n,n) and p.dtype==bool
                if name=="A_filtered":
                    assert np.array_equal(p,base_masks[n])
                hits,small,tiny = set(),set(),set()
                frag = []
                overlap = union = b_overlap = b_area = 0
                for j,r in enumerate(masks):
                    y,a,gt = truths[n][j]
                    common = p[j]&y
                    if r["label"]!="Blast":
                        b_overlap += int(common.sum())
                        b_area += int(y.sum())
                        continue
                    overlap += int(common.sum())
                    union += int((p[j]|y).sum())
                    d,sizes = components(p[j])
                    inter = np.zeros((len(gt),len(sizes)),int)
                    np.add.at(inter,(a[common]-1,d[common]-1),1)
                    iou = inter/(gt[:,None]+sizes-inter)
                    ii,jj = linear_sum_assignment(-iou)
                    match = {k:v for k,v in zip(ii,jj) if iou[k,v]>=.50}
                    frag.extend(int(area) for k,area in enumerate(sizes) if k not in match.values())
                    for k,area in enumerate(gt):
                        key = (r["id"],int(k+1))
                        if k in match:
                            hits.add(key)
                        if area<32*(n//128)**2:
                            small.add(key)
                        if area<=4*(n//128)**2:
                            tiny.add(key)
                assert len(small)==(116 if n==128 else 133)
                if name=="A_filtered":
                    prior_hits[n] = hits
                old = prior_hits[n]
                assert len(old&tiny)==2 and len(old&small)==(27 if n==128 else 23)
                rows = [r for r in targets if r["model"]==name and int(r["grid"])==n]
                assert len(rows)==len(small)
                target = {(r["id"],int(r["region"])):(int(r["previous"]),int(r["matched"]),int(r["tiny"])) for r in rows}
                assert target=={k:(int(k in old),int(k in hits),int(k in tiny)) for k in small}
                pre = "native_" if n==512 else ""
                assert abs(float(row[pre+"iou"])-overlap/union)<1e-12
                check[pre+"small"] = len(hits&small)
                check[pre+"tiny"] = len(hits&tiny)
                check["lost"+str(n)] = len((old-hits)&small)
                check["native_unmatched" if n==512 else "unmatched_128"] = len(frag)
                if n==512:
                    check["singletons"] = frag.count(1)
                else:
                    assert abs(float(row["brown"])-b_overlap/b_area)<1e-12
                changes.append((len((old-hits)&small),len((hits-old)&small),len(old-hits),len(hits-old),int((p!=base_masks[n]).sum())))
            kept = not any(check[k] for k in ("lost128","lost512","blast_lost"))
            strict = kept and check["healthy"]<115 and check["small"]>27 and check["native_small"]>23
            fragment = check["native_unmatched"]<=136 and not check["singletons"]
            partial = kept and check["healthy"]<=115 and (check["healthy"]<115 or check["small"]>27 or check["native_small"]>23)
            check.update(preserves_ids=int(kept),strict_goal=int(strict),fragmentation_ok=int(fragment),
                         gain_without_tradeoff=int(partial),passes=int(strict and fragment))
            assert all(int(row[k])==v for k,v in check.items()),(name,row,check)
            print(name, *(check[k] for k in ("healthy","healthy_lost","healthy_added","blast","blast_lost","blast_added","small","native_small","native_unmatched","singletons","passes")),changes)
            all_rows.append(row)
    return all_rows

def release(rows):
    current = {r["model"]:r for r in rows}
    assert len(rows)==len(current)==22
    assert {r["model"]:r for r in read(B/"current_scores.csv")}==current
    history = read("../13_Hard_Negatives/Benchmark/comparison.csv")+read("../13_Hard_Negatives/Benchmark/Regional/comparison.csv")
    table = read(B/"comparison.csv")
    by_name = {r["model"]:r for r in table}
    assert len(history)==103 and len(table)==len(by_name)==123
    for r in history:
        assert all(by_name[r["model"]][k]==v for k,v in r.items())
    for k,r in current.items():
        merged = k.replace("control_","decoder14_") if k.startswith("control_") else k
        assert by_name[merged]==dict(r,model=merged)
    for file,col in [("both_grids","model"),("screen","method"),("fragments","tag")]:
        assert Counter(r[col] for r in read(B/(file+".csv")))=={k:2 for k in by_name}
    decision = Path("selected.json")
    rec = metadata(B/"release_check.json")
    assert rec["protocol_sha"]==sha(B/"protocol.md")=="de58708aef3f102385dd323796bc616c28068240178f88f8beb75de0f481d862"
    assert sha(B/"secondary.md")=="5ecf61632620f3d205e5579e3aa12a5de8f25832be65bd6aa735fd37b82693f8"
    assert rec["decision_sha"]==sha(decision)
    choice = dict(model="FT",mode="dual") if current["FT_dual"]["passes"]=="1" else dict(model="A",mode="filtered")
    assert metadata(decision)==rec["selected"]==choice
    assert rec["primary"]=="FT_dual"
    records = read(B/"external_photos.csv")
    assert len(records)==22*23
    assert {(r["model"],r["id"]) for r in records}=={(m,r["id"]) for m in current for r in external}
    assert all(int(r["flag"])==int(int(r["largest"])>=8) for r in records)
    for r in read(B/"external_healthy.csv"):
        assert int(r["alerts"])==sum(int(v["flag"]) for v in records if v["model"]==r["model"])
    print("External records",len(records),"alerts",sum(int(v["flag"]) for v in records))
    print("Verified selection",choice)

if __name__=="__main__":
    expected = inputs()
    for tag in list(arms)[1:]:
        training(tag,expected)
    scores = evaluate(list(arms)+["control2"])
    assert {r["model"] for r in scores if r["model"].startswith("control2_")}=={"control2_filtered","control2_dual"}
    release([r for r in scores if not r["model"].startswith("control2_")])

