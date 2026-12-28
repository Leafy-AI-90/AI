"""One frozen exploratory fit. Inputs restricted to training and development rows."""
import csv
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, label
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from regional import NEIGH, LEVELS, proposals, filter_mask

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]
CACHE = HERE.parent / "Training/cache"
A = "d5a9ea6de129ed2dd49ee693f14c9cdab7d0ee26bfa0a92813763df9ef3f8014"


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(path, records):
    with (HERE / path).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def load(name):
    return np.load(CACHE / (name + ".npy"), mmap_mode="r")


def project(p):
    return (p[1::4, 1::4] + p[1::4, 2::4] + p[2::4, 1::4] + p[2::4, 2::4]) * .25


def pool(mask):
    return mask.reshape(128, 4, 128, 4).max((1, 3)).astype(bool)


def extract():
    dense = read(OUT / "04_Models/encoder/training.csv")
    partial = read(OUT / "10_Round2/approved.csv")
    healthy = read(OUT / "12_Augmentation/Healthy/train.csv")
    dev = [r for r in read(OUT.parent / "RicePilot/Training/split.csv") if r["role"] == "dev"]
    sets = {"train": dense + partial + healthy, "dev": dev}
    assert [len(x) for x in sets.values()] == [391, 30]
    assert len({r["sha"] for name in sets for r in read(CACHE / f"{name}.csv")}) == 421
    X, rows, photos = [], [], {}
    with zipfile.ZipFile(Path.home() / "Downloads/Rice_handoff.zip") as z:
        for split, manifest in sets.items():
            assert json.loads((CACHE / f"{split}_ready.json").read_text())["encoder_sha"] == A
            records = read(CACHE / f"{split}.csv")
            p = load(split + "_teacher")
            y = load("targets" if split == "train" else "dev_y")
            levels = [None] + [load(split + str(k)) for k in range(1, 5)]
            for i, (info, record) in enumerate(zip(manifest, records, strict=True)):
                uid, kind = record["id"], record["kind"]
                assert info["id"] == uid and record["sha"] in [info.get(k) for k in ("sha", "sha256", "image_sha256")]
                assert kind in ("Blast", "approved", "Healthy", "Brownspot")
                prob = project(p[i])
                if (prob >= .90).sum() < 8:
                    continue
                feats = [None] + [a[i] for a in levels[1:]]
                candidates = list(proposals(prob, feats))
                if not candidates:
                    continue
                pos = kind in ("Blast", "approved")
                group = info.get("group") or uid
                fold = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 5 if split == "train" else -1
                protect = np.zeros_like(prob, dtype=bool)
                if pos:
                    if split == "train":
                        ref = y[i].astype(bool)
                    else:
                        mask = Image.open(io.BytesIO(z.read("Rice_handoff/" + info["mask"]))).convert("L")
                        ref = np.asarray(mask.resize((512, 512), Image.Resampling.NEAREST)) > 127
                        protect |= y[i, 0] > .5
                    native = binary_closing(np.pad(p[i] >= .90, 1), NEIGH)[1:-1, 1:-1]
                    ids, n = label(native, NEIGH)
                    hit = np.bincount(ids[ref], minlength=n + 1) > 0
                    hit[0] = False
                    protect |= pool(ref | hit[ids])
                base = dict(split=split, id=uid, source=info["source"], kind=kind, fold=fold)
                assert uid not in photos
                photos[uid] = dict(**base, positive=int(pos), n=len(candidates), marked=0)
                for k, region, x in candidates:
                    target = int(np.any(region & protect)) if pos else 0
                    photos[uid]["marked"] += target
                    if pos and target == 0:
                        target = -1   # safety checks only
                    rows.append(dict(**base, region=k, area=int(region.sum()), target=target))
                    X.append(x)
    return np.stack(X), rows, photos


def learn(X, y, ids):
    counts = Counter(ids)
    weights = np.array([1. / counts[i] for i in ids])
    for k in (0, 1):
        sel = y == k
        weights[sel] *= len(counts) / (2 * weights[sel].sum())
    std = StandardScaler().fit(X, sample_weight=weights)
    factor = np.concatenate([np.repeat([1, 2], c) / np.sqrt(c) for c in LEVELS])
    clf = LogisticRegression(C=2., max_iter=1000, tol=1e-8)
    clf.fit(std.transform(X) * factor, y, sample_weight=weights)
    assert clf.n_iter_[0] < 1000
    w = clf.coef_[0] * factor / std.scale_
    b = float(clf.intercept_[0] - std.mean_ @ w)
    assert np.allclose(expit(X @ w + b), clf.predict_proba(std.transform(X) * factor)[:, 1])
    return w, b


def run():
    assert not (HERE / "lock.json").exists(), "Use a separate directory for reproduction"
    X, rows, photos = extract()
    folds = np.array([r["fold"] for r in rows])
    y = np.array([r["target"] for r in rows])
    ids = np.array([r["id"] for r in rows])
    train = (folds >= 0) & (y >= 0)
    cross = np.empty(len(y))
    for k in range(5):
        fit, val = train & (folds != k), folds == k
        assert not set(ids[fit]) & set(ids[val])
        w, b = learn(X[fit], y[fit], ids[fit])
        cross[val] = expit(X[val] @ w + b)
    w, b = learn(X[train], y[train], ids[train])
    final = expit(X @ w + b)
    cross[folds < 0] = final[folds < 0]
    for r, s, t in zip(rows, cross, final):
        r.update(grouped_or_dev=s, final=t)
    for uid, photo in photos.items():
        sel = ids == uid
        photo.update(grouped_or_dev=cross[sel].max(), final=final[sel].max())
    minimum = min(min(r["grouped_or_dev"], r["final"]) for r in photos.values() if r["positive"])
    cutoff = float(np.clip(minimum - .03, 0., .35))
    frozen = dict(encoder=A, cutoff=cutoff, bias=b, weights=w.tolist())
    (HERE / "frozen.json").write_text(json.dumps(frozen, separators=(",", ":")))
    groups = defaultdict(list)
    for uid, r in photos.items():
        r.update(reject_grouped_or_dev=int(r["grouped_or_dev"] < cutoff), reject_final=int(r["final"] < cutoff))
        assert not r["positive"] or not (r["reject_grouped_or_dev"] or r["reject_final"])
        groups[r["split"], r["source"], r["kind"]].append(r)
    summary = []
    for (split, src, kind), rr in sorted(groups.items()):
        summary.append(dict(split=split, source=src, kind=kind, alerts=len(rr),
            proposals=sum(r["n"] for r in rr), marked=sum(r["marked"] for r in rr),
            min_grouped_or_dev=min(r["grouped_or_dev"] for r in rr),
            reject_grouped_or_dev=sum(r["reject_grouped_or_dev"] for r in rr),
            reject_final=sum(r["reject_final"] for r in rr)))
    for split in ("train", "dev"):
        p = load(split + "_teacher")
        levels = [load(split + str(k)) for k in range(1, 5)]
        for i, r in enumerate(read(CACHE / f"{split}.csv")):
            uid = r["id"]
            if uid not in photos:
                continue
            features = [None] + [a[i] for a in levels]
            prob = project(p[i])
            for side, mask in ((128, prob >= .90), (512, p[i] >= .90)):
                result = filter_mask(None, prob >= .90, prob, features, mask if side == 512 else None)
                expect = np.zeros_like(mask) if photos[uid]["reject_final"] else mask
                assert np.array_equal(result, expect)
    save("proposals.csv", rows)
    save("photo_scores.csv", list(photos.values()))
    save("source_checks.csv", summary)
    hashes = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()
              for f in ("Protocol.md", "regional.py", "fit.py", "frozen.json", "photo_scores.csv", "source_checks.csv", "proposals.csv")}
    result = dict(cutoff=cutoff, minimum_protected=minimum, samples=Counter(map(str, y[train])), sha256=hashes)
    (HERE / "lock.json").write_text(json.dumps(result, indent=2))
    print(result)
    print((HERE / "source_checks.csv").read_text())


if __name__ == "__main__":
    run()
