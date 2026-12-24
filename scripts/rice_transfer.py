"""Rice spot segmentation with cached ImageNet features and multiscale decoder."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.nn import functional as F

from leafy_ai.vision import load_backbone, sha256

ROOT = Path(__file__).resolve().parents[1]
SIDE = 256
SIZE = 128
MODEL = "mobilenet_v3_large"
LAYER_IDS = (1, 3, 6, 12, 15)


def read_records():
    d = pd.read_csv(ROOT / "runs/rice_more/manifest.csv")
    if (
        d.split.value_counts().to_dict() != dict(train=176, validation=25)
        or d.sha256.duplicated().any()
    ):
        raise ValueError("Unexpected training selection")
    for c in ("group_id", "family", "sha256"):
        if d.groupby(c).split.nunique().max() != 1:
            raise ValueError("Split overlap")
    expected = pd.read_csv(ROOT / "data/rice_review.csv").query(
        'split=="validation" and use_for_pilot'
    )
    v = d[d.split == "validation"]
    if set(zip(v.pair, v.sha256, strict=True)) != set(
        zip(expected.pair, expected.sha256, strict=True)
    ):
        raise ValueError("Validation changed")
    return d


def refine(d):
    labels = pd.read_csv(ROOT / "data/rice_refinement.csv", keep_default_na=False)
    if labels.pair.duplicated().any() or not set(labels.action) <= set(
        ["skip", "trace", "source", "exclude"]
    ):
        raise ValueError("Invalid review")
    removal = labels[labels.action == "exclude"]
    exclude = d.merge(removal, on=["pair", "sha256"], validate="one_to_one")
    if len(exclude) != len(removal) or not exclude.split.eq("train").all():
        raise ValueError("Never remove validation photos")
    keep = d[~d.pair.isin(removal.pair)]
    add = labels[labels.action.isin(["trace", "source"])]
    pool = pd.read_csv(ROOT / "runs/rice/pairs.csv")
    extra = pool.merge(add, on=["pair", "sha256"], validate="one_to_one")
    if len(extra) != len(add) or not extra.split.eq("train").all() or not extra.usable.all():
        raise ValueError("Unexpected addition")
    refined = pd.concat([keep, extra], ignore_index=True)
    if refined.sha256.duplicated().any() or any(
        refined.groupby(c).split.nunique().max() != 1 for c in ["group_id", "family"]
    ):
        raise ValueError("Possible overlapping views")
    return refined


def draw_mask(polys):
    mask = Image.new("L", (360, 360))
    for poly in polys.split("|"):
        points = list(map(int, poly.split()))
        if len(points) < 6 or len(points) % 2 or max(points) > 359 or min(points) < 0:
            raise ValueError("Invalid polygon")
        ImageDraw.Draw(mask).polygon(points, fill=255)
    return mask


def inputs(d):
    photos = []
    masks = []
    for r in d.itertuples():
        if sha256(ROOT / r.photo) != r.sha256:
            raise ValueError("Unexpected photo")
        with Image.open(ROOT / r.photo) as im, Image.open(ROOT / r.mask) as m:
            if im.size != m.size:
                raise ValueError("Unexpected shape")
            photos.append(np.asarray(im.convert("RGB").resize((SIDE, SIDE))))
            if getattr(r, "action", None) == "trace":
                if r.split != "train":
                    raise ValueError("Never redraw validation masks")
                m = draw_mask(r.polygons_xy_360)
            masks.append(np.asarray(m.convert("L").resize((SIDE, SIDE), Image.Resampling.NEAREST)))
    return torch.tensor(np.stack(photos)).permute(0, 3, 1, 2) / 255, torch.tensor(np.stack(masks))[
        :, None
    ] / 255


def conv(i, o, k=3):
    return nn.Sequential(
        nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.BatchNorm2d(o), nn.SiLU()
    )


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.bottom = nn.Sequential(conv(160, 64, 1), conv(64, 64))
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(conv(i, o), conv(o, o))
                for i, o in [(64 + 112, 64), (64 + 40, 48), (48 + 24, 32), (32 + 16 + 3, 16)]
            ]
        )
        self.head = nn.Sequential(nn.Conv2d(16, 4, 1), nn.PixelShuffle(2))

    def forward(self, feats):
        x = self.bottom(feats[-1])
        for block, skip in zip(self.blocks, reversed(feats[:-1]), strict=True):
            x = block(
                torch.cat(
                    [F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False), skip],
                    1,
                )
            )
        return self.head(x)


class Pyramid(nn.Module):
    """Use pooled high resolution detail and progressively coarser context."""

    def __init__(self):
        super().__init__()
        self.project = nn.ModuleList(conv(i, 16, 1) for i in [76, 24, 40, 112, 160])
        self.head = nn.Sequential(
            conv(80, 40, 1),
            conv(40, 32),
            nn.Dropout2d(0.08),
            nn.Conv2d(32, 16, 1),
            nn.PixelShuffle(4),
        )

    def forward(self, feats):
        maps = [F.pixel_unshuffle(feats[0], 2), *feats[1:]]
        projected = [p(x) for p, x in zip(self.project, maps, strict=True)]
        return self.head(
            torch.cat(
                [
                    F.interpolate(x, size=maps[0].shape[-2:], mode="bilinear", align_corners=False)
                    for x in projected
                ],
                1,
            )
        )


def features(enc, x):
    x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    z = F.avg_pool2d(x, 2)
    ans = []
    for i, layer in enumerate(enc):
        x = layer(x)
        if i in LAYER_IDS:
            ans.append(torch.cat([x, z], 1) if i == 1 else x)
    return ans


def turn(x, i):
    if i >= 4:
        x = x.flip(3)
    return torch.rot90(x, i % 4, (2, 3))


def undo(x, i):
    x = torch.rot90(x, -(i % 4), (2, 3))
    return x.flip(3) if i >= 4 else x


@torch.no_grad()
def cache(enc, x):
    parts = [features(enc, b.contiguous(memory_format=torch.channels_last)) for b in x.split(8)]
    return [
        torch.cat(group).contiguous(memory_format=torch.channels_last)
        for group in zip(*parts, strict=True)
    ]


def stats(q, t, threshold):
    r = q >= threshold
    gt = t.bool()
    tp = int((r & gt).sum())
    fp = int((r & ~gt).sum())
    fn = int((~r & gt).sum())
    tn = int((~r & ~gt).sum())
    return dict(
        threshold=threshold,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        IoU=tp / max(1, tp + fp + fn),
        recall=tp / max(1, tp + fn),
        precision=tp / max(1, tp + fp),
    )


def reference(d, size=SIZE):
    return (
        torch.tensor(
            np.stack(
                [
                    np.asarray(
                        Image.open(ROOT / p)
                        .convert("L")
                        .resize((size, size), Image.Resampling.NEAREST)
                    )
                    for p in d["mask"]
                ]
            )
        )[:, None]
        > 127
    )


def train(name, epochs, variants, seed, refined=False):
    start = time.time()
    torch.manual_seed(seed)
    out = ROOT / "runs" / name
    out.mkdir(exist_ok=False)
    d = read_records()
    if refined:
        d = refine(d)
    d.to_csv(out / "manifest.csv", index=False)
    v = d[d.split == "validation"]
    x, y = inputs(d[d.split == "train"])
    z, _ = inputs(v)
    gt = reference(v)
    encoder = (
        load_backbone(MODEL, ROOT / "models/weights")
        .features[:16]
        .eval()
        .requires_grad_(False)
        .to(memory_format=torch.channels_last)
    )
    net = (Pyramid() if refined else Decoder()).to(memory_format=torch.channels_last)
    print(
        "network",
        sum(p.numel() for p in encoder.parameters()),
        sum(p.numel() for p in net.parameters()),
        flush=True,
    )
    valid = cache(encoder, z)
    banks = []
    for aug in [0, 5, 2, 7, 1, 4, 3, 6][:variants]:
        view = turn(x, aug)
        if refined and aug in (5, 7):
            light = torch.rand(len(x), 1, 1, 1) * 0.34 + 0.83
            view = (view * light + torch.rand(len(x), 3, 1, 1) * 0.04 - 0.02).clamp(0, 1)
        banks.append((cache(encoder, view), turn(y, aug)))
        print("cache", aug, time.time() - start, flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.00006)
    best = -1
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        losses = []
        for idx in torch.randperm(len(y)).split(8):
            feats, masks = banks[torch.randint(len(banks), ()).item()]
            target = masks[idx]
            logits = net([f[idx] for f in feats])
            prob = logits.sigmoid()
            ce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=torch.tensor(3.0))
            dice = 1 - (2 * (prob * target).sum() + 1) / (prob.sum() + target.sum() + 1)
            loss = ce + dice
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat(
                [net([f[i : i + 8] for f in valid]).sigmoid() for i in range(0, len(gt), 8)]
            )
            pred = F.interpolate(pred, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
        for thr in [0.3, 0.5, 0.7, 0.85]:
            row = dict(epoch=epoch, loss=np.mean(losses), **stats(pred, gt, thr))
            history.append(row)
            if row["IoU"] > best:
                best = row["IoU"]
                torch.save(
                    {"encoder": encoder.state_dict(), "decoder": net.state_dict()}, out / "spot.pt"
                )
                meta = dict(
                    refined=refined,
                    validation=row,
                    seed=seed,
                    epochs=epochs,
                    variants=variants,
                    checkpoint=sha256(out / "spot.pt"),
                )
                (out / "model.json").write_text(json.dumps(meta, indent=2))
        pd.DataFrame(history).to_csv(out / "training.csv", index=False)
        print(
            epoch,
            round(time.time() - start, 1),
            round(np.mean(losses), 4),
            round(max(h["IoU"] for h in history[-4:]), 4),
            round(best, 4),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="rice_transfer")
    p.add_argument("--epochs", type=int, default=22)
    p.add_argument("--variants", type=int, choices=range(1, 9), default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--refined", action="store_true")
    train(**vars(p.parse_args()))
