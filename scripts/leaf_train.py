"""Whole frame training. Run from repository root with src on PYTHONPATH."""

import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from rice_transfer import Pyramid, features, turn
from torch.nn import functional as F

from leafy_ai.vision import load_backbone


def read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def groups():
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            x = parent[x]
        return x

    for r in read("leaf/pairs.csv"):
        a, b = sorted([root(r["photo_id_a"]), root(r["photo_id_b"])])
        parent[b] = a
    return root


def prepare(extra):
    root = groups()
    split = {r["photo_id"]: r["split"] for r in read("leaf/bok_split.csv")}
    rows = read("leaf/leaf_outlines_v2.csv")
    if extra:
        rows += read("leaf/cabbage.csv")
    data = defaultdict(list)
    for r in rows:
        data[r["photo_id"]].append(r)
    meta = []
    for key, rs in data.items():
        src = rs[0]["source_dataset"]
        group = (
            key
            if src == "bokchoy"
            else key.split("/")[2]
            if src == "cabbage"
            else root(key)
        )
        meta.append((key, src, group))
    val = set()
    for src in ("ricebd", "paddydoctor", "cabbage"):
        g = sorted({group for _, s, group in meta if s == src})
        random.Random(42).shuffle(g)
        val.update(g[: round(len(g) * 0.2)])
    ids = []
    images = []
    masks = []
    for key, src, g in meta:
        part = split.get(key, "val" if g in val else "train")
        ids.append((key, src, g, part))
        path = (
            Path("cabbage") / key
            if src == "cabbage"
            else Path("Bok_Choy_Dataset/images" if src == "bokchoy" else "rice")
            / (key + ".jpg")
        )
        with Image.open(path) as im:
            w, h = im.size
            assert (w, h) == (
                int(data[key][0]["width_px"]),
                int(data[key][0]["height_px"]),
            ), key
            images.append(np.asarray(im.convert("RGB").resize((256, 256))))
        m = Image.new("L", (w, h))
        draw = ImageDraw.Draw(m)
        for r in data[key]:
            draw.polygon(json.loads(r["polygon"]), fill=1)
        masks.append(np.asarray(m.resize((256, 256), Image.Resampling.NEAREST)))
    assert not {g for _, _, g, p in ids if p == "val"} & {
        g for _, _, g, p in ids if p == "train"
    }
    assert all(m.any() for m in masks)
    return (
        ids,
        torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2),
        torch.from_numpy(np.stack(masks))[:, None],
    )


def run(extra):
    tag = "ablation" if extra else "base"
    ids, x, y = prepare(extra)
    dest = Path("leaf") / tag
    dest.mkdir(exist_ok=True)
    with open(dest / "split.csv", "w") as f:
        csv.writer(f).writerows([["photo_id", "source", "group", "split"], *ids])
    train = torch.tensor([i for i, r in enumerate(ids) if r[-1] == "train"])
    valid = torch.tensor([i for i, r in enumerate(ids) if r[-1] == "val"])
    enc = (
        load_backbone("mobilenet_v3_large", "models/weights")
        .features[:16]
        .eval()
        .requires_grad_(False)
        .to(memory_format=torch.channels_last)
    )
    print(tag, len(train), len(valid), flush=True)
    for seed in range(3):
        torch.manual_seed(seed)
        net = Pyramid().to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 24, 6e-5)
        start = time.time()
        for epoch in range(24):
            net.train()
            for idx in train[torch.randperm(len(train))].split(8):
                a = (0, 5, 2, 7)[torch.randint(4, ()).item()]
                t = turn(y[idx].float(), a)
                f = features(
                    enc,
                    turn(x[idx].float() / 255, a).contiguous(
                        memory_format=torch.channels_last
                    ),
                )
                out = net(f)
                p = out.sigmoid()
                ce = F.binary_cross_entropy_with_logits(
                    out, t, pos_weight=torch.tensor(3.0)
                )
                dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
                opt.zero_grad(set_to_none=True)
                (ce + dice).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
                opt.step()
            sched.step()
            print(tag, seed, epoch, round(time.time() - start, 1), flush=True)
        net.eval()
        torch.save(net.state_dict(), dest / f"{seed}.pt")
        with torch.no_grad(), open(dest / f"{seed}.csv", "w") as f:
            writer = csv.writer(f)
            writer.writerow(["photo_id", "source", "group", "tp", "fp", "fn"])
            for idx in valid.split(8):
                p = net(features(enc, x[idx].float() / 255)).sigmoid() >= 0.85
                t = y[idx].bool()
                for i, a, b in zip(idx, p, t, strict=True):
                    writer.writerow(
                        [
                            *ids[i][:3],
                            int((a & b).sum()),
                            int((a & ~b).sum()),
                            int((~a & b).sum()),
                        ]
                    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    run("--cabbage" in sys.argv)
