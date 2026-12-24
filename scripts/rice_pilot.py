"""Pilot on individually screened public masks. Load only reviewed records."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/rice"


def network():
    return nn.Sequential(
        nn.Conv2d(3, 12, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(12, 12, 3, padding=2, dilation=2),
        nn.ReLU(),
        nn.Conv2d(12, 12, 3, padding=4, dilation=4),
        nn.ReLU(),
        nn.Conv2d(12, 8, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(8, 1, 1),
    )


def load(expanded=False):
    pairs = pd.read_csv(OUT / "pairs.csv")
    approved = pd.read_csv(ROOT / "data/rice_review.csv").query("use_for_pilot")
    if expanded:
        extra = pd.read_csv(ROOT / "data/rice_extra.csv").query("use_for_pilot")
        if not extra.split.eq("train").all():
            raise ValueError("Extra pairs must be training only")
        approved = pd.concat([approved, extra])
    f = approved.merge(pairs, on=["pair", "split", "sha256"], validate="one_to_one")
    if (
        len(f) != len(approved)
        or not f.usable.all()
        or (not expanded and f.group_id.duplicated().any())
        or f.groupby("group_id").split.nunique().max() > 1
        or f.sha256.duplicated().any()
    ):
        raise ValueError("Review changed pair identities or group membership")

    if expanded:
        # Filename families can join unrelated leaves, so err on side of exclusion.
        overlap = f.split.eq("train") & f.family.isin(f[f.split == "validation"].family)
        f[overlap].to_csv(OUT.parent / "rice_more" / "excluded.csv", index=False)
        f = f[~overlap]
        f.to_csv(OUT.parent / "rice_more" / "manifest.csv", index=False)
        print(f.groupby("split").group_id.agg(["size", "nunique"]), flush=True)

    def data(s):
        t = f[f.split == s]
        x = np.stack(
            [np.asarray(Image.open(ROOT / p).convert("RGB").resize((128, 128))) for p in t.photo]
        )
        y = np.stack(
            [
                np.asarray(Image.open(ROOT / p).resize((128, 128), Image.Resampling.NEAREST))
                for p in t["mask"]
            ]
        )
        return torch.tensor(x).permute(0, 3, 1, 2) / 127.5 - 1, torch.tensor(y[:, None]) / 255

    return data("train"), data("validation")


def main(expanded=False):
    folder = OUT
    if expanded:
        folder = OUT.parent / "rice_more"
        folder.mkdir(exist_ok=False)
    torch.manual_seed(42)
    (x, y), (v, t) = load(expanded)
    net = network().to(memory_format=torch.channels_last) if expanded else network()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    best = -1
    history = []
    for epoch in range(1, 31 if expanded else 21):
        net.train()
        for i in torch.randperm(len(y)).split(8):
            if expanded:
                for dim in (2, 3):
                    if torch.rand(()) < 0.5:
                        x[i], y[i] = x[i].flip(dim), y[i].flip(dim)
            z = net(x[i])
            p = z.sigmoid()
            loss = (
                nn.functional.binary_cross_entropy_with_logits(
                    z, y[i], pos_weight=torch.tensor(5.0)
                )
                + 1
                - (2 * (p * y[i]).sum() + 1) / (p.sum() + y[i].sum() + 1)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            q = net(v).sigmoid()
        for threshold in [0.3, 0.5, 0.7, 0.85]:
            r = q >= threshold
            gt = t.bool()
            tp = (r & gt).sum().item()
            fp = (r & ~gt).sum().item()
            fn = (~r & gt).sum().item()
            tn = (~r & ~gt).sum().item()
            row = dict(
                epoch=epoch,
                threshold=threshold,
                train=len(y),
                validation=len(t),
                pixel_IoU=tp / (tp + fp + fn),
                tp=tp,
                fp=fp,
                fn=fn,
                tn=tn,
            )
            history.append(row)
            if row["pixel_IoU"] > best:
                best = row["pixel_IoU"]
                torch.save(net.state_dict(), folder / "rice.pt")
                (folder / "pilot.json").write_text(json.dumps(row, indent=2))
                tiles = []
                for im, mask, pred in zip(v, t, r, strict=True):
                    photo = ((im.permute(1, 2, 0) + 1) * 127.5).round().byte().numpy()
                    tiles.append(
                        np.hstack(
                            [photo]
                            + [
                                np.repeat(m[0].numpy()[:, :, None], 3, axis=2).astype("uint8") * 255
                                for m in [mask, pred]
                            ]
                        )
                    )
                Image.fromarray(np.vstack(tiles)).save(folder / "predictions.png")
    pd.DataFrame(history).to_csv(folder / "thresholds.csv", index=False)
    print((folder / "pilot.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--expanded", action="store_true")
    main(parser.parse_args().expanded)
