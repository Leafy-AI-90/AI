"""Train or apply visible blade segmentation in manually framed single leaf crops."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageOps
from torch import nn

from leafy_ai.vision import sha256

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/blades"
SIDE = 96


def crop(im, points):
    if len(points) < 6 or len(points) % 2 or min(points) < 0 or max(points) > 199:
        raise ValueError("Invalid outline")
    mask = Image.new("L", (200, 200))
    ImageDraw.Draw(mask).polygon(points, fill=255)
    left, t, r, b = mask.getbbox()
    # Round outward to coarse framing, then pad to leave some background.
    box = (
        max(0, left // 10 * 10 - 10),
        max(0, t // 10 * 10 - 10),
        min(200, ((r + 9) // 10) * 10 + 10),
        min(200, ((b + 9) // 10) * 10 + 10),
    )
    photo = im.resize((200, 200)).crop(box).resize((SIDE, SIDE))
    target = mask.crop(box).resize((SIDE, SIDE), Image.Resampling.NEAREST)
    return photo, target, box


def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1),
        nn.BatchNorm2d(o),
        nn.ReLU(),
        nn.Conv2d(o, o, 3, padding=1),
        nn.BatchNorm2d(o),
        nn.ReLU(),
    )


class Blades(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = block(5, 12)
        self.middle = block(12, 24)
        self.low = block(24, 32)
        self.up = block(56, 16)
        self.final = nn.Sequential(block(28, 12), nn.Conv2d(12, 1, 1))

    def forward(self, x):
        h = torch.linspace(-1, 1, x.size(2), device=x.device).abs()
        coords = torch.stack(torch.meshgrid(h, h, indexing="ij")).expand(x.size(0), 2, -1, -1)
        a = self.encoder(torch.cat([x, coords], 1))
        b = self.middle(nn.functional.avg_pool2d(a, 2))
        c = self.low(nn.functional.avg_pool2d(b, 2))
        d = self.up(torch.cat([b, nn.functional.interpolate(c, scale_factor=2)], 1))
        return self.final(torch.cat([a, nn.functional.interpolate(d, scale_factor=2)], 1))


def data():
    f = pd.read_csv(ROOT / "data/processed/greens.csv")
    annotations = pd.read_csv(ROOT / "data/leaf_outlines.csv")
    f = annotations.merge(f, on="id", validate="one_to_one")
    if len(f) != len(annotations) or f.groupby("group_id").split.nunique().max() != 1:
        raise ValueError("Check review and observer IDs")
    photos = []
    masks = []
    boxes = []
    for row in f.itertuples():
        if sha256(ROOT / row.photo) != row.sha256:
            raise ValueError("Changed photo")
        with Image.open(ROOT / row.photo) as im:
            photo, target, box = crop(
                ImageOps.exif_transpose(im).convert("RGB"),
                list(map(int, row.vertices_xy_200.split())),
            )
        photos.append(np.asarray(photo))
        masks.append(np.asarray(target))
        boxes.append(box)
    f["box"] = boxes
    return (
        f,
        torch.tensor(np.stack(photos)).permute(0, 3, 1, 2) / 127.5 - 1,
        torch.tensor(np.stack(masks))[:, None] / 255,
    )


def preview(f, x, y, p, out):
    grid = Image.new("RGB", (5 * 204, ((len(f) + 4) // 5) * 123), "#172727")
    draw = ImageDraw.Draw(grid)
    for i, r in enumerate(f.itertuples()):
        im = Image.fromarray(((x[i].permute(1, 2, 0) + 1) * 127.5).round().byte().numpy())
        u = i % 5 * 204
        v = i // 5 * 123
        grid.paste(im, (u, v))
        review = im.copy()
        for mask, color in [(y[i], "#ff7a25"), (p[i], "#2affea")]:
            a = mask[0].bool()
            edge = a & (nn.functional.avg_pool2d(a[None].float(), 3, stride=1, padding=1)[0] < 1)
            review.paste(color, (0, 0, SIDE, SIDE), Image.fromarray(edge.numpy()))
        grid.paste(review, (u + 98, v))
        draw.text((u + 4, v + 97), f"{r.id}  {r.label}   {r.split}")
    grid.save(out)


def fit():
    torch.manual_seed(42)
    f, x, y = data()
    OUT.mkdir(exist_ok=False)
    preview(f, x, y, torch.zeros_like(y), OUT / "labels.png")
    tr = np.where(f.split == "train")[0]
    va = np.where(f.split == "validation")[0]
    net = Blades().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    hist = []
    for epoch in range(1, 41):
        net.train()
        for j in torch.randperm(len(tr)).split(6):
            idx = tr[j.numpy().reshape(-1)]
            inputs = x[idx]
            target = y[idx]
            for dim in [2, 3]:
                if torch.rand(()) < 0.5:
                    inputs = inputs.flip(dim)
                    target = target.flip(dim)
            logits = net(inputs)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        hist.append(dict(epoch=epoch, last_batch_loss=loss.item()))
    pd.DataFrame(hist).to_csv(OUT / "training.csv", index=False)
    torch.save(net.state_dict(), OUT / "blades.pt")
    f.to_csv(OUT / "manifest.csv", index=False)
    with torch.inference_mode():
        pred = net.eval()(x[va]) >= 0
    gt = y[va].bool()
    tp = (gt & pred).sum((1, 2, 3))
    union = (gt | pred).sum((1, 2, 3))
    df = f.iloc[va].copy()
    df["IoU"] = (tp / union).numpy()
    df["ellipse_IoU"] = ellipse_score(gt).numpy()
    df.to_csv(OUT / "validation.csv", index=False)
    info = dict(
        train=len(tr),
        validation=len(va),
        mean_IoU=float(df.IoU.mean()),
        ellipse_mean_IoU=float(df.ellipse_IoU.mean()),
        pooled_IoU=float(tp.sum() / union.sum()),
        checkpoint=sha256(OUT / "blades.pt"),
    )
    print(info)
    (OUT / "model.json").write_text(json.dumps(info, indent=2))
    preview(df, x[va], y[va], pred, OUT / "validation.png")


def ellipse_score(gt):
    z = torch.linspace(-1, 1, SIDE)
    guess = (z[None, :] ** 2 + z[:, None] ** 2) <= 0.65**2
    return (gt & guess).sum((1, 2, 3)) / (gt | guess).sum((1, 2, 3))


def predict(photo, model, out):
    net = Blades()
    if sha256(model / "blades.pt") != json.loads((model / "model.json").read_text())["checkpoint"]:
        raise ValueError("Changed weights")
    net.load_state_dict(torch.load(model / "blades.pt", weights_only=True, map_location="cpu"))
    im = ImageOps.exif_transpose(Image.open(photo)).convert("RGB")
    x = torch.tensor(np.asarray(im.resize((SIDE, SIDE)))).permute(2, 0, 1) / 127.5 - 1
    with torch.inference_mode():
        mask = net.eval()(x[None])[0, 0] >= 0
    Image.fromarray(mask.numpy().astype("uint8") * 255).resize(
        im.size, Image.Resampling.NEAREST
    ).save(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--predict", nargs=3, type=Path, metavar=("CROP", "FOLDER", "MASK"))
    args = p.parse_args()
    if args.predict:
        predict(*args.predict)
    else:
        fit()
