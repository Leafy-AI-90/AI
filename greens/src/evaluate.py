"""Replay final checkpoints, require identical counts and build self-contained evaluation."""
import argparse
import base64
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image, __version__ as pil_version
from safetensors.torch import load_file

from data import ROOT, WEIGHTS, prepare
from model import Pyramid, encoder, features

METRICS = ("iou", "dice", "precision", "recall")


def measures(counts):
    tp, fp, fn = np.asarray(counts).T
    numerator = np.array([tp, 2*tp, tp, tp])
    denominator = np.array([tp+fp+fn, 2*tp+fp+fn, tp+fp, tp+fn])
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float),
                     where=denominator > 0).T


def intervals(c):
    # Keep each photograph intact. Use identical draws for all seeds.
    c = np.asarray(c, dtype=np.int64)
    rng = np.random.default_rng(42)
    draws = rng.integers(len(c), size=(10000, len(c)))
    boot = measures(c[draws].sum(axis=1))
    return np.vstack([measures(c.sum(axis=0)), np.quantile(boot, [0.025, 0.975], axis=0)]).T


def encode(a, fmt="PNG"):
    stream = io.BytesIO()
    Image.fromarray(a).save(stream, format=fmt, quality=95, subsampling=0)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def counts(p, t):
    return int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())


def checks(seed_dir, seed, actual):
    hist = json.loads((seed_dir / "history.json").read_text())
    if [(h["seed"], h["epoch"]) for h in hist] != [(seed, i+1) for i in range(24)]:
        raise ValueError("Missing epochs")
    expected = [(r["photo_id"], int(r["tp"]), int(r["fp"]), int(r["fn"]))
                for r in read(seed_dir / "counts.csv")]
    if expected != actual or len(actual) != 115:
        raise ValueError(f"Checkpoint replay changed counts for seed {seed}")


@torch.no_grad()
def evaluate(run, out, seeds):
    torch.set_num_threads(4)
    out.mkdir(exist_ok=True, parents=True)
    ids, x, y = prepare()
    if [list(map(str, r)) for r in ids] != [list(r.values()) for r in read(run / "split.csv")]:
        raise ValueError("Changed split or mask")
    indices = torch.tensor([i for i,r in enumerate(ids) if r[1] == "val"])
    enc = encoder(WEIGHTS)
    models = []
    for seed in seeds:
        net = Pyramid().to(memory_format=torch.channels_last)
        net.load_state_dict(load_file(run / f"seed_{seed}/decoder.safetensors"))
        models.append(net.eval())
    photos, by_seed, detail = [], [[] for _ in seeds], []
    for idx in indices.split(8):
        maps = features(enc, x[idx].float()/255)
        preds = [(net(maps).sigmoid() >= 0.85)[:,0] for net in models]
        for j, i in enumerate(idx):
            key, _, plants, _, _ = ids[i]
            t = y[i,0].bool()
            photo = dict(id=key, plants=plants, image=encode(x[i].permute(1,2,0).numpy(), "JPEG"),
                         truth=encode(t.numpy().astype("uint8")*255), pred=[], iou=[])
            for seed in seeds:
                p = preds[seed][j]
                tp, fp, fn = counts(p,t)
                by_seed[seed].append((key,tp,fp,fn))
                score = dict(zip(METRICS, measures([tp,fp,fn]).tolist(), strict=True))
                detail.append(dict(photo_id=key,seed=seed,plants=plants,tp=tp,fp=fp,fn=fn,
                                   **score, predicted_to_reference=(tp+fp)/(tp+fn)))
                photo["pred"].append(encode(p.numpy().astype("uint8")*255))
                photo["iou"].append(score["iou"])
            photos.append(photo)
    summary, rows, strata = [], [], []
    sensitivity, secondary = [], []
    evidence = ROOT/"audit/evidence"
    subjects = {r["photo_id"]:r for r in read(evidence/"plant_groups.csv")}
    labels = {r["photo_id"]:r for r in read(evidence/"photos.csv")}
    if len(subjects) != 575 or len(labels) != 575:
        raise ValueError("Missing audit records")
    for key, split, plants, area, sha in ids:
        q = labels[key]
        if (q["mask_sha256_256"], int(q["instances"]), int(q["mask_pixels_256"]), subjects[key]["split"]) != (sha, plants, area, split):
            raise ValueError(f"Independent audit mask mismatch: {key}")
    train_groups = {r["component"] for r in subjects.values() if r["split"] == "train"}
    edge = {r["photo_id"] for r in read(evidence / "polygons.csv") if int(r["on_outer_edge"])}
    for photo in photos:
        group = subjects[photo["id"]]
        photo["mixed"] = group["component"] in train_groups
        if photo["mixed"] == bool(int(group["sensitivity_val"])):
            raise ValueError("Inconsistent audit flags")
    for row in detail:
        group = subjects[row["photo_id"]]
        row.update(component=group["component"], sensitivity_val=int(group["sensitivity_val"]))
    for seed in seeds:
        actual = by_seed[seed]
        checks(run / f"seed_{seed}", seed, actual)
        c = np.array([v[1:] for v in actual])
        result = {"seed":seed}
        for metric,(point,lo,hi) in zip(METRICS,intervals(c),strict=True):
            result[metric] = [float(point),float(lo),float(hi)]
            rows.append(dict(seed=seed,metric=metric,estimate=point,lower95=lo,upper95=hi))
        summary.append(result)
        grouped = {}
        for key, tp, fp, fn in actual:
            link = subjects[key]["component"]
            if link not in train_groups:
                grouped.setdefault(link, np.zeros(3, dtype=np.int64))
                grouped[link] += (tp,fp,fn)
        filtered = {"seed": seed}
        for metric,(point,lo,hi) in zip(METRICS,intervals([grouped[k] for k in sorted(grouped)]),strict=True):
            filtered[metric] = [float(point),float(lo),float(hi)]
            secondary.append(dict(seed=seed,metric=metric,estimate=point,lower95=lo,upper95=hi,
                                  photos=sum(not p["mixed"] for p in photos),components=len(grouped)))
        sensitivity.append(filtered)
        for group, keep in [("all", np.ones(len(photos),dtype=bool)),
                            ("one plant", np.array([p["plants"]==1 for p in photos])),
                            ("outline at frame edge", np.array([p["id"] in edge for p in photos])),
                            ("no outline at frame edge", np.array([p["id"] not in edge for p in photos])),
                            ("flagged overlap", np.array([p["mixed"] for p in photos])),
                            ("screened remainder", np.array([not p["mixed"] for p in photos])),
                            ("multiple plants", np.array([p["plants"]>1 for p in photos]))]:
            a = c[keep]
            if len(a) == 0:
                continue
            tp,fp,fn = a.sum(axis=0)
            individual = measures(a)[:,0]
            strata.append(dict(seed=seed,group=group,n=len(a),tp=tp,fp=fp,fn=fn,
                               **dict(zip(METRICS,measures(a.sum(axis=0)),strict=True)),
                               mean_photo_iou=individual.mean(),minimum_iou=individual.min(),
                               under_085=int((individual<.85).sum()),
                               empty=int(((a[:,0]+a[:,1])==0).sum()),area_ratio=(tp+fp)/(tp+fn)))
        print("Replayed",seed,result,flush=True)
    table(out / "metrics.csv", rows)
    table(out / "sensitivity.csv", secondary)
    table(out / "per_photo.csv", detail)
    table(out / "subgroups.csv", strata)
    info = dict(python=sys.version,torch=torch.__version__,torchvision=torchvision.__version__,
                pillow=pil_version,numpy=np.__version__,threads=4,threshold=0.85,
                bootstrap_rng=42,draws=10000,unit="photograph",n_validation=len(photos),
                checked_masks=len(ids),replayed_photo_predictions=len(detail),
                decoder_sha256=[hashlib.sha256((run / f"seed_{s}/decoder.safetensors").read_bytes()).hexdigest()
                                for s in seeds])
    (out / "verification.json").write_text(json.dumps(info,indent=2))
    if len(seeds) == 3:
        template = Path(__file__).with_name("gallery.html").read_text(encoding="utf-8-sig")
        if template.count("__REPORT_JSON__") != 1:
            raise ValueError("Unexpected template")
        body = json.dumps(dict(summary=summary,photos=photos,sensitivity=sensitivity),separators=(",",":"))
        (out / "Validation.html").write_text(template.replace("__REPORT_JSON__",body),encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run",type=Path,default=ROOT/"runs/bok_v1")
    p.add_argument("--out",type=Path,default=ROOT/"reports")
    p.add_argument("--check-first",action="store_true",help="Replay seed zero only, without gallery")
    a = p.parse_args()
    evaluate(a.run, a.out/"check_first" if a.check_first else a.out, range(1 if a.check_first else 3))
