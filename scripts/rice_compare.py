"""Compare paired validation masks, count connected spots and run offline inference."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from rice_pilot import network
from rice_transfer import (
    ROOT,
    SIDE,
    SIZE,
    Decoder,
    Pyramid,
    features,
    inputs,
    read_records,
    reference,
    stats,
    turn,
    undo,
)
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F
from torchvision import models

from leafy_ai.vision import sha256


def restore(folder: Path):
    """Load local weights with no remote model downloads."""
    info = json.loads((folder / "model.json").read_text())
    if sha256(folder / "spot.pt") != info["checkpoint"]:
        raise ValueError("Unexpected model file")
    state = torch.load(folder / "spot.pt", map_location="cpu", weights_only=True)
    enc = models.mobilenet_v3_large(weights=None).features[:16]
    net = Pyramid() if info.get("refined") else Decoder()
    enc.load_state_dict(state["encoder"])
    net.load_state_dict(state["decoder"])
    return (
        enc.eval().to(memory_format=torch.channels_last),
        net.eval().to(memory_format=torch.channels_last),
        info["validation"]["threshold"],
    )


@torch.inference_mode()
def infer(enc, net, x, views=1):
    """Mean of probabilities after reversing each reflected view."""
    if views not in (1, 4):
        raise ValueError("Choose 1 or 4 views")
    preds = []
    for a in [0, 4, 6, 2][:views]:
        values = [
            net(features(enc, t.contiguous(memory_format=torch.channels_last))).sigmoid()
            for t in turn(x, a).split(8)
        ]
        preds.append(undo(torch.cat(values), a))
    return torch.stack(preds).mean(0)


def resize(q, size):
    return F.interpolate(q, size=(size, size), mode="bilinear", align_corners=False)


def predict(folder, photo, out, views):
    enc, net, threshold = restore(folder)
    with Image.open(photo) as src:
        im = ImageOps.exif_transpose(src).convert("RGB")
    x = torch.tensor(np.asarray(im.resize((SIDE, SIDE)))).permute(2, 0, 1)[None] / 255
    prob = infer(enc, net, x, views)
    q = F.interpolate(prob, size=(im.height, im.width), mode="bilinear", align_corners=False)
    mask = Image.fromarray((q[0, 0].numpy() >= threshold).astype("uint8") * 255)
    out.mkdir(parents=True, exist_ok=False)
    mask.save(out / "mask.png")
    marked = Image.blend(im, Image.new("RGB", im.size, "#ff387e"), 0.5)
    Image.composite(marked, im, mask).save(out / "overlay.png")
    (out / "inference.json").write_text(
        json.dumps(
            dict(
                views=views,
                threshold=threshold,
                checkpoint=sha256(folder / "spot.pt"),
                photo=sha256(photo),
            ),
            indent=2,
        )
    )


def counts(gt, pred):
    """Count 8 connected components with one to one IoU >= .50 matches."""
    g, n = label(gt, structure=np.ones((3, 3)))
    p, m = label(pred, structure=np.ones((3, 3)))
    table = np.bincount((g * (m + 1) + p).ravel(), minlength=(n + 1) * (m + 1)).reshape(
        n + 1, m + 1
    )
    inter = table[1:, 1:]
    union = table.sum(1)[1:, None] + table.sum(0)[None, 1:] - inter
    iou = inter / np.maximum(union, 1)
    i, j = linear_sum_assignment((iou >= 0.50).astype(int), maximize=True)
    match = int((iou[i, j] >= 0.5).sum())
    return dict(components=n, found=match, proposed=m)


def record(tag, q, t, threshold, v):
    rows = []
    for i, r in enumerate(v.itertuples()):
        pred = q[i, 0] >= threshold
        truth = t[i, 0]
        rows.append(
            dict(
                method=tag,
                pair=r.pair,
                source=r.source_label,
                grid=t.shape[-1],
                **stats(q[i], t[i], threshold),
                **counts(truth.numpy(), pred.numpy()),
            )
        )
    return rows


def aggregate(df):
    rows = []
    for (tag, grid), sub in df.groupby(["method", "grid"]):
        for name, g in [("All", sub), *list(sub.groupby("source"))]:
            tp, fp, fn, tn, found, total, proposed = (
                g[["tp", "fp", "fn", "tn", "found", "components", "proposed"]].sum().tolist()
            )
            rows.append(
                dict(
                    method=tag,
                    grid=grid,
                    source=name,
                    n=len(g),
                    threshold=g.threshold.iloc[0],
                    IoU=tp / max(1, tp + fp + fn),
                    mean_IoU=g.IoU.mean(),
                    precision=tp / max(1, tp + fp),
                    recall=tp / max(1, tp + fn),
                    specificity=tn / max(1, tn + fp),
                    dice=2 * tp / max(1, 2 * tp + fp + fn),
                    tp=tp,
                    fp=fp,
                    fn=fn,
                    tn=tn,
                    components=total,
                    found=found,
                    proposed=proposed,
                )
            )
    return pd.DataFrame(rows)


def preview(v, masks, out, title="VALIDATION"):
    """Keep validation ordering. Each tile has same 128 pixel grid."""
    size = 160
    headers = ["Input", "Reference", *masks]
    for k in range(0, len(v), 5):
        image = Image.new(
            "RGB", (174 * len(headers) + 16, min(5, len(v) - k) * 195 + 85), "#102124"
        )
        draw = ImageDraw.Draw(image)
        draw.text(
            (14, 10),
            f"RICE    /    {title}    {k + 1:02d}   to   {min(k + 5, len(v)):02d}",
            font=ImageFont.load_default(size=17),
        )
        for h, txt in enumerate(headers):
            draw.text((14 + h * 174, 44), txt, fill="#9be9cb", font=ImageFont.load_default(size=15))
        for n, r in enumerate(v.iloc[k : k + 5].itertuples()):
            x0 = 14
            y0 = 68 + 195 * n
            im = Image.open(ROOT / r.photo).convert("RGB").resize((size, size))
            image.paste(im, (x0, y0))
            image_mask = (
                Image.open(ROOT / r.mask)
                .convert("L")
                .resize((SIZE, SIZE), Image.Resampling.NEAREST)
            )
            draw.text(
                (x0, y0 + size + 5),
                Path(r.pair).stem,
                fill="#c2d9da",
                font=ImageFont.load_default(size=13),
            )
            for u, (_key, a) in enumerate(
                [("Reference", np.asarray(image_mask) > 127)]
                + [(key, pred[k + n, 0].numpy()) for key, pred in masks.items()]
            ):
                mask = Image.fromarray(a.astype("uint8") * 255).resize(
                    (size, size), Image.Resampling.NEAREST
                )
                color = "#fcb847" if u == 0 else "#21ebdc"
                tile = Image.composite(
                    Image.blend(im, Image.new("RGB", im.size, color), 0.66), im, mask
                )
                xx = x0 + 174 * (u + 1)
                image.paste(tile, (xx, y0))
                if u:
                    gt = np.asarray(image_mask) > 127
                    score = (gt & a).sum() / max(1, (gt | a).sum())
                    draw.text(
                        (xx, y0 + size + 5),
                        f"IoU   {score:.1%}",
                        fill="#d3e4e6",
                        font=ImageFont.load_default(size=13),
                    )
        image.save(out / f"comparison_{k // 5 + 1}.jpg", quality=94)


@torch.inference_mode()
def evaluate(out, folders, challenge=False):
    out.mkdir(parents=True, exist_ok=False)
    d = read_records()
    v = d[d.split == "validation"].reset_index(drop=True)
    if challenge:
        # Previously omitted candidates, never used to choose weights or thresholds.
        pool = pd.read_csv(ROOT / "runs/rice/validation_spot.csv")
        used = pd.concat([d, *[pd.read_csv(folder / "manifest.csv") for folder in folders]])
        v = pool[
            ~pool.group_id.isin(used.group_id)
            & ~pool.family.isin(used.family)
            & ~pool.sha256.isin(used.sha256)
        ].reset_index(drop=True)
        if not len(v) or not v.split.eq("validation").all():
            raise ValueError("Invalid challenge selection")
    v.to_csv(out / "selection.csv", index=False)
    x, _ = inputs(v)
    gt = reference(v)
    if set(zip(v.width, v.height, strict=True)) != {(300, 300)}:
        raise ValueError("Unexpected native size")
    full = reference(v, 300)
    net = network()
    base = ROOT / "runs/rice_more"
    net.load_state_dict(torch.load(base / "rice.pt", weights_only=True, map_location="cpu"))
    z = np.stack(
        [np.asarray(Image.open(ROOT / p).convert("RGB").resize((SIZE, SIZE))) for p in v.photo]
    )
    q = net.eval()(torch.tensor(z).permute(0, 3, 1, 2) / 127.5 - 1).sigmoid()
    threshold = json.loads((base / "pilot.json").read_text())["threshold"]
    if not challenge and stats(q, gt, threshold)["tp"] != 7673:
        raise ValueError("Baseline mismatch")
    masks = {"Original": q >= threshold}
    rows = record("Original", q, gt, threshold, v)
    baseline_full = F.interpolate((q >= threshold).float(), size=(300, 300), mode="nearest-exact")
    rows += record("Original", baseline_full, full, threshold, v)
    for folder in folders:
        enc, net, threshold = restore(folder)
        key = "Pyramid" if isinstance(net, Pyramid) else "Decoder"
        for views in (1, 4):
            name = key + (" x4" if views == 4 else "")
            q = infer(enc, net, x, views)
            val = resize(q, SIZE)
            if views == 1 and not challenge:
                meta = json.loads((folder / "model.json").read_text())["validation"]
                if abs(stats(val, gt, threshold)["IoU"] - meta["IoU"]) > 0.0001:
                    raise ValueError("Check validation replay")
            masks[name] = val >= threshold
            rows += record(name, val, gt, threshold, v)
            rows += record(name, resize(q, 300), full, threshold, v)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_photo.csv", index=False)
    summary = aggregate(df)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.query("grid==128").round(4).to_string(index=False), flush=True)
    preview(v, masks, out, "CHALLENGE" if challenge else "VALIDATION")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(required=True)
    a = sub.add_parser("predict")
    for name in ["folder", "photo", "out"]:
        a.add_argument(name, type=Path)
    a.add_argument("--views", type=int, choices=(1, 4), default=1)
    a.set_defaults(fn=predict)
    a = sub.add_parser("evaluate")
    a.add_argument("out", type=Path)
    a.add_argument("folders", type=Path, nargs="+")
    a.add_argument("--challenge", action="store_true")
    a.set_defaults(fn=evaluate)
    args = vars(p.parse_args())
    args.pop("fn")(**args)
