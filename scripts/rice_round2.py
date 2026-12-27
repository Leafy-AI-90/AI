"""Run from repo root with PYTHONPATH=src:scripts. Supply native photos in photos/."""

import csv, io, json, random, zipfile, resource, time, sys
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import label
import torch
from torch.nn import functional as F
from torchvision import models
from rice_more_masks import (
    Pyramid,
    original,
    read_records,
    refine,
    validation,
    features,
    turn,
    VIEWS,
    EPOCHS,
    THRESHOLD,
)

torch.set_num_threads(3)
out = Path("round2")
out.mkdir(exist_ok=True)
archive = zipfile.ZipFile("Leafy_Round2_1000.zip")


def table(name):
    return list(csv.DictReader(io.TextIOWrapper(archive.open(name + ".csv"))))


base = refine(read_records())
ext = validation(Path("external").resolve())
orig = dict(zip(base.pair, zip(*original(base))))
fixed = dict(zip(base.pair, base.split))
for r in ext.itertuples():
    orig[r.id] = (r.photo, r.mask)
    fixed[r.id] = "external"
assert Counter(fixed.values()) == dict(train=180, validation=25, external=14)
rot, polygons, small, unknown = (
    {},
    defaultdict(list),
    defaultdict(list),
    defaultdict(list),
)
seen = {
    r["photo_id"] for name in ["outlines", "skipped", "uncertain"] for r in table(name)
}
for r in table("outlines"):
    i = r["photo_id"]
    rot[i] = int(r["rotation_applied"])
    a = np.array(json.loads(r["polygon"])).reshape(-1, 2)
    target = small if np.ptp(a, axis=0).max() < 15 else polygons
    target[i].append(a.round().astype(int).flatten().tolist())
for r in table("uncertain"):
    unknown[r["photo_id"]].append((float(r["approx_x"]), float(r["approx_y"])))
assert sum(map(len, polygons.values())) == 2221


def image(i):
    im = Image.open(orig[i][0] if i in orig else Path("photos") / (i + ".jpg")).convert(
        "RGB"
    )
    return im.rotate(-rot.get(i, 0), expand=True) if rot.get(i) else im


def mask(i, size):
    if i in orig:
        m = orig[i][1]
        return (
            (m if isinstance(m, Image.Image) else Image.open(m))
            .convert("L")
            .resize(size, 0)
        )
    m = Image.new("L", size)
    for poly in polygons[i]:
        ImageDraw.Draw(m).polygon(poly, 255)
    return m


def split():
    ids = sorted(seen) + sorted(orig)
    parents = {}

    def root(i):
        parents.setdefault(i, i)
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def join(i, j):
        parents[root(j)] = root(i)

    for r in table("pairs"):
        join(r["photo_id_a"], r["photo_id_b"])
    for _, g in base.groupby("group_id"):
        for i in g.pair:
            join(g.pair.iloc[0], i)
    a = []
    for i in ids:
        im = image(i)
        a.append(
            np.array(im.convert("L").resize((12, 12), Image.Resampling.LANCZOS), float)
        )
    a = np.array(a)
    a -= a.mean((1, 2), keepdims=True)
    a /= np.maximum(np.linalg.norm(a.reshape(len(ids), -1), axis=1), 1e-10)[
        :, None, None
    ]
    for k in range(4):
        c = np.rot90(a, k, (1, 2)).reshape(len(ids), -1) @ a.reshape(len(ids), -1).T
        for u, v in zip(*np.where(np.triu(c > 0.92, 1))):
            join(ids[u], ids[v])
    groups = defaultdict(list)
    for i in ids:
        groups[root(i)].append(i)
    pool = sorted(groups)
    random.Random(42).shuffle(pool)
    result = []
    n = 0
    for j in pool:
        g = groups[j]
        held = {fixed[i] for i in g if i in fixed}
        if len(held) > 1:
            if held != {"train", "validation"}:
                raise ValueError(("fixed split collision", g))
            print(
                "Quarantined training rows", [i for i in g if fixed.get(i) == "train"]
            )
            held = {"validation"}
        if held:
            role = held.pop()
        else:
            role = "holdout" if n < 200 else "train"
            if role == "holdout":
                n += len(g)
        for i in g:
            source = (
                ("external" if fixed.get(i) == "external" else "original")
                if i in fixed
                else ("ricebd" if i.startswith("blast_") else "paddydoctor")
            )
            result.append(
                [
                    i,
                    min(g),
                    role,
                    source,
                    len(polygons.get(i, [])),
                    len(unknown.get(i, [])),
                ]
            )
    d = pd.DataFrame(
        result, columns=["photo", "group", "split", "source", "outlines", "uncertain"]
    )
    assert d.groupby("group").split.nunique().max() == 1
    print(
        len(groups),
        max(map(len, groups.values())),
        d.groupby(["source", "split"]).agg(
            {"photo": "size", "outlines": "sum", "uncertain": "sum"}
        ),
        flush=True,
    )
    d["excluded"] = d.photo.map(fixed).eq("train") & d.split.ne("train")
    d.to_csv(out / "split.csv", index=False)
    return d


if __name__ == "__main__" and "split" in sys.argv:
    split()
    sys.exit()


def training_data(ids, native):
    # Compact uint8 storage. Use only positive tiles plus freshly sampled backgrounds.
    positives, backgrounds = [], []
    for i in ids:
        im = image(i)
        if not native:
            im = im.resize((256, 256))
        m = mask(i, im.size)
        valid = Image.new("L", im.size, 1)
        for poly in small.get(i, []):
            ImageDraw.Draw(valid).polygon(poly, 0)
        for x, y in unknown.get(i, []):
            ImageDraw.Draw(valid).rectangle((x - 128, y - 128, x + 128, y + 128), 0)
        for y in range(0, im.height, 256):
            for x in range(0, im.width, 256):
                box = (x, y, x + 256, y + 256)
                target = np.asarray(m.crop(box)) > 127
                keep = (np.asarray(valid.crop(box)) > 0) | target
                if not keep.any():
                    continue
                if target.any():
                    positives.append((np.asarray(im.crop(box)), target, keep))
                elif i in orig or (not unknown.get(i) and not small.get(i)):
                    backgrounds.append((i, box))
    return positives, backgrounds


def background(item):
    i, box = item
    im = image(i)
    return (
        np.asarray(im.crop(box)),
        np.zeros((256, 256), bool),
        np.asarray(Image.new("L", im.size, 1).crop(box), bool),
    )


def batch(items):
    x, y, k = zip(*items)
    return (
        torch.from_numpy(np.stack(x)).permute(0, 3, 1, 2).float() / 255,
        torch.from_numpy(np.stack(y))[:, None].float(),
        torch.from_numpy(np.stack(k))[:, None].float(),
    )


def train(enc, ids, run, seed):
    pos, bg = training_data(ids, run != "R0")
    print(
        run,
        seed,
        len(ids),
        "positive",
        len(pos),
        "background pool",
        len(bg),
        flush=True,
    )
    torch.manual_seed(seed)
    net = Pyramid().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=6e-5)
    rng = random.Random(seed)
    for e in range(EPOCHS):
        start = time.time()
        data = pos + [
            background(item) for item in rng.sample(bg, min(len(bg), len(ids)))
        ]
        net.train()
        for idx in torch.randperm(len(data)).split(8):
            a = VIEWS[torch.randint(len(VIEWS), ()).item()]
            x, t, k = [turn(z, a) for z in batch([data[j] for j in idx.tolist()])]
            with torch.no_grad():
                f = features(enc, x.contiguous(memory_format=torch.channels_last))
            logits = net(f)
            p = logits.sigmoid() * k
            ce = F.binary_cross_entropy_with_logits(
                logits, t, weight=k, pos_weight=torch.tensor(3.0), reduction="sum"
            ) / k.sum().clamp(min=1)
            dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + (t * k).sum() + 1)
            opt.zero_grad(set_to_none=True)
            (ce + dice).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
        sched.step()
        print(
            run,
            seed,
            e + 1,
            round(time.time() - start, 1),
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            flush=True,
        )
    return net.eval()


@torch.no_grad()
def predict(enc, net, im, native):
    if not native:
        im = im.resize((256, 256))
    q = np.zeros((im.height, im.width), np.float32)
    boxes = [
        (x, y, min(x + 256, im.width), min(y + 256, im.height))
        for y in range(0, im.height, 256)
        for x in range(0, im.width, 256)
    ]
    for off in range(0, len(boxes), 8):
        part = boxes[off : off + 8]
        a = np.stack(
            [np.asarray(im.crop((x, y, x + 256, y + 256))) for x, y, _, _ in part]
        )
        f = features(enc, torch.from_numpy(a).permute(0, 3, 1, 2).float() / 255)
        for b, (x, y, r, d) in zip(net(f).sigmoid()[:, 0].numpy(), part):
            q[y:d, x:r] = b[: d - y, : r - x]
    return torch.from_numpy(q)[None, None]


def evaluate(enc, net, tests, run, seed):
    folder = out / f"{run}_{seed}"
    folder.mkdir(exist_ok=True)
    rows = []
    for group, ids in tests.items():
        for i in ids:
            im = image(i)
            gt = mask(i, im.size)
            instances = (
                len(polygons.get(i, []))
                if i in seen
                else label(np.asarray(gt) > 127, np.ones((3, 3)))[1]
            )
            pred = predict(enc, net, im, run != "R0")
            np.savez_compressed(
                folder / (i.replace("/", "_") + ".npz"),
                prob=pred.numpy()[0, 0].astype("float16"),
            )
            for grid, size in [("native", im.size), ("128", (128, 128))]:
                q = F.interpolate(
                    pred, size=size[::-1], mode="bilinear", align_corners=False
                )[0, 0].numpy()
                t = np.asarray(gt.resize(size, 0)) > 127
                for th in (0.3, 0.5, 0.7, THRESHOLD):
                    p = q >= th
                    tp = int((p & t).sum())
                    rows.append(
                        [
                            group,
                            i,
                            grid,
                            th,
                            bool(unknown.get(i)),
                            instances,
                            tp,
                            int(p.sum()) - tp,
                            int(t.sum()) - tp,
                        ]
                    )
    frame = pd.DataFrame(
        rows,
        columns="dataset photo grid threshold uncertain instances tp fp fn".split(),
    )
    frame.to_csv(folder / "counts.csv", index=False)
    return frame


def summarize(frame):
    outputs = []
    for (name, grid, th), block in frame.groupby(["dataset", "grid", "threshold"]):
        for clean in (False, True):
            d = block[~block.uncertain] if clean else block
            if not len(d):
                continue
            counts = d[["tp", "fp", "fn"]].to_numpy()
            tp, fp, fn = counts.sum(0)
            bt, bf, bn = (
                counts[np.random.default_rng(42).integers(len(d), size=(5000, len(d)))]
                .sum(1)
                .T
            )
            lo, hi = np.nanquantile(
                bt / np.where(bt + bf + bn, bt + bf + bn, np.nan), [0.025, 0.975]
            )

            def ratio(a, b):
                return a / b if b else np.nan

            outputs.append(
                dict(
                    dataset=name,
                    grid=grid,
                    threshold=th,
                    clean=clean,
                    n=len(d),
                    uncertain=d.uncertain.sum(),
                    instances=d.instances.sum(),
                    IoU=ratio(tp, tp + fp + fn),
                    low=lo,
                    high=hi,
                    Dice=ratio(2 * tp, 2 * tp + fp + fn),
                    precision=ratio(tp, tp + fp),
                    recall=ratio(tp, tp + fn),
                )
            )
    return pd.DataFrame(outputs)


def main():
    d = pd.read_csv(out / "split.csv")
    assert d.groupby("group").split.nunique().max() == 1
    train_ids = [i for i in base.pair if i in set(d.query("split=='train'").photo)]
    new = d.query("split=='train' and outlines>0").photo.tolist()
    tests = {
        "internal": base.query("split=='validation'").pair.tolist(),
        "external": ext.id.tolist(),
    }
    for source in ("ricebd", "paddydoctor"):
        tests[source] = d.query(
            "source==@source and split=='holdout' and outlines>0"
        ).photo.tolist()
    assert len(tests["internal"]) == 25 and len(tests["external"]) == 14
    enc = (
        models.mobilenet_v3_large(weights="IMAGENET1K_V2")
        .features[:16]
        .requires_grad_(False)
        .eval()
        .to(memory_format=torch.channels_last)
    )
    for seed in range(3):
        for run in ("R0", "R1", "R2"):
            path = out / "results.csv"
            previous = pd.read_csv(path) if path.exists() else pd.DataFrame()
            if (
                len(previous)
                and ((previous.run == run) & (previous.seed == seed)).any()
            ):
                continue
            ids = train_ids + (new if run == "R2" else [])
            net = train(enc, ids, run, seed)
            torch.save(net.state_dict(), out / f"{run}_{seed}.pt")
            summary = summarize(evaluate(enc, net, tests, run, seed))
            summary["run"], summary["seed"] = run, seed
            summary["peak_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            print(
                summary.query("not clean and threshold==0.85").to_string(index=False),
                flush=True,
            )
            pd.concat([previous, summary]).to_csv(out / "temp.csv", index=False)
            (out / "temp.csv").replace(path)


if __name__ == "__main__":
    main()
