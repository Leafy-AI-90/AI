"""Compare training sets with a fixed Pyramid recipe, fixed final epoch and fixed threshold.

A  existing 180 photos
B  A plus screened PlantSeg and RBNet training masks
C  B at 384 pixels
D  B with later encoder blocks trained at a lower rate
E  B plus reviewed spots or explicitly requested historical drafts. Pixels outside checked boxes carry no loss.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from rice_compare import restore
from rice_external import validation
from rice_transfer import (
    ROOT,
    Pyramid,
    cache,
    draw_mask,
    features,
    read_records,
    reference,
    refine,
    stats,
    turn,
)
from torch.nn import functional as F

EPOCHS = 24
THRESHOLD = 0.85
VIEWS = (0, 5, 2, 7)


def tensors(photos, masks, side):
    x = [np.asarray(Image.open(p).convert("RGB").resize((side, side))) for p in photos]
    y = []
    for m in masks:
        im = m if isinstance(m, Image.Image) else Image.open(m)
        y.append(np.asarray(im.convert("L").resize((side, side), Image.Resampling.NEAREST)))
    return (
        torch.tensor(np.stack(x)).permute(0, 3, 1, 2) / 255,
        (torch.tensor(np.stack(y))[:, None] > 127).float(),
    )


def original(rows):
    masks = [
        draw_mask(r.polygons_xy_360) if getattr(r, "action", None) == "trace" else ROOT / r.mask
        for r in rows.itertuples()
    ]
    return [ROOT / p for p in rows.photo], masks


def screened():
    """Published training masks that passed screening and resemble no reserved photo."""
    m = pd.read_csv(ROOT / "external/masks.csv")
    held = m[m.split != "train"]
    related = set(" ".join(held.similar_to.dropna()).split())
    c = m[m.screen == "training_candidate"]
    near = c.similar_to.fillna("").map(lambda t: bool(set(t.split()) & set(held.id)))
    c = c[~c.id.isin(related) & ~near]
    base = ROOT / "external"
    return [base / p for p in c.image], [base / p for p in c.binary_mask]


def drafts(table, folder, size=384, allow_unreviewed=False):
    """Return photos, masks and loss weights. Human decisions replace AI checks once present."""
    photos, masks, weights = [], [], []
    rows = pd.read_csv(table)
    if "independent" in set(rows.ai_check):
        raise ValueError("Independent sample belongs in agreement checks only")
    if not allow_unreviewed:
        if not rows.decision.isin(["accept", "redrawn", "reject", "uncertain"]).all():
            raise ValueError("Finish human review before training")
        if "reviewer" not in rows or rows.reviewer.fillna("").astype(str).str.strip().eq("").any():
            raise ValueError("Every decision needs a reviewer")
        if not rows.decision.isin(["accept", "redrawn"]).any():
            raise ValueError("No approved spots")
    if (rows.decision != "pending").any():
        rows["use"] = rows.decision.isin(["accept", "redrawn"])
    else:
        rows["use"] = rows.ai_check == "good"
    for name, spots in rows.groupby("id"):
        good = spots[spots.use]
        if good.empty:
            continue
        mask = np.zeros((size, size), np.uint8)
        weight = np.zeros((size, size), np.uint8)
        for r in good.itertuples():
            x, y, w, h = [t * size for t in json.loads(r.box)]
            w, h = w * 0.75 + 3, h * 0.75 + 3
            weight[max(0, int(y - h)) : int(y + h) + 1, max(0, int(x - w)) : int(x + w) + 1] = 255
        for r in spots[~spots.use].itertuples():
            x, y, w, h = [t * size for t in json.loads(r.box)]
            weight[
                max(0, int(y - h / 2)) : int(y + h / 2) + 1,
                max(0, int(x - w / 2)) : int(x + w / 2) + 1,
            ] = 0
        for p in good.polygon.map(json.loads):
            cv2.fillPoly(mask, [np.rint(p).astype(np.int32).reshape(-1, 2)], 255)
        photos.append(folder / f"{name}.png")
        masks.append(Image.fromarray(mask))
        weights.append(Image.fromarray(weight))
    return photos, masks, weights


def run(tag, data, side, seed, valid, weights=None, tune=False):
    start = time.time()
    enc, _, _ = restore(ROOT / "runs/rice_pyramid")
    x, y = tensors(*data, side)
    w = torch.ones_like(y)
    if weights:
        w[-len(weights) :] = tensors(data[0][-len(weights) :], weights, side)[1]
    torch.manual_seed(seed)
    net = Pyramid()
    groups = [dict(params=net.parameters(), lr=0.002)]
    if tune:
        for layer in enc[7:]:
            layer.requires_grad_(True)
        groups.append(dict(params=[p for p in enc.parameters() if p.requires_grad], lr=1e-4))
    banks = [
        (turn(x, a) if tune else cache(enc, turn(x, a)), turn(y, a), turn(w, a)) for a in VIEWS
    ]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, 6e-6 if tune else 6e-5)
    every = [p for g in groups for p in g["params"]] if tune else list(net.parameters())
    for _ in range(EPOCHS):
        net.train()
        for idx in torch.randperm(len(y)).split(8):
            f, target, keep = banks[torch.randint(len(banks), ()).item()]
            t, k = target[idx], keep[idx]
            out = net(features(enc, f[idx]) if tune else [q[idx] for q in f])
            p = out.sigmoid() * k
            ce = F.binary_cross_entropy_with_logits(
                out, t, weight=k, pos_weight=torch.tensor(3.0), reduction="sum"
            ) / k.sum().clamp(min=1)
            dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + (t * k).sum() + 1)
            opt.zero_grad(set_to_none=True)
            (ce + dice).backward()
            torch.nn.utils.clip_grad_norm_(every, 5)
            opt.step()
        sched.step()
    net.eval()
    row = dict(tag=tag, side=side, seed=seed, n=len(y))
    with torch.no_grad():
        for name, (photos, masks, truth) in valid.items():
            z = tensors(photos, masks, side)[0]
            q = torch.cat([net(features(enc, b)).sigmoid() for b in z.split(4)])
            q = F.interpolate(q, size=(128, 128), mode="bilinear", align_corners=False)
            s = stats(q, truth, THRESHOLD)
            for key in ("IoU", "recall", "precision"):
                row[f"{name}_{key}"] = round(s[key], 4)
    row["seconds"] = round(time.time() - start)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--setups", default="ABC")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--drafts", type=Path, help="spot table, needed for E")
    p.add_argument("--draft-photos", type=Path, help="folder of ID.png photos, needed for E")
    p.add_argument("--allow-unreviewed", action="store_true", help="Reproduce historical E only")
    args = p.parse_args()
    d = refine(read_records())
    inside = d[d.split == "validation"]
    outside = validation(ROOT / "external")
    valid = dict(
        internal=(
            [ROOT / q for q in inside.photo],
            list(ROOT / q for q in inside["mask"]),
            reference(inside),
        ),
        external=(list(outside.photo), list(outside["mask"]), reference(outside)),
    )
    a = original(d[d.split == "train"])
    more = screened() if set(args.setups) & set("BCDE") else ([], [])
    b = (a[0] + more[0], a[1] + more[1])
    plans = dict(A=(a, 256, {}), B=(b, 256, {}), C=(b, 384, {}), D=(b, 256, dict(tune=True)))
    if "E" in args.setups:
        extra = drafts(args.drafts, args.draft_photos, allow_unreviewed=args.allow_unreviewed)
        plans["E"] = ((b[0] + extra[0], b[1] + extra[1]), 256, dict(weights=extra[2]))
    rows = []
    for seed in args.seeds:
        for tag in args.setups:
            data, side, options = plans[tag]
            rows.append(run(tag, data, side, seed, valid, **options))
            print(json.dumps(rows[-1]), flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
