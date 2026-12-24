"""Fit MobileNetV3 classifier only. Validation only. Run from repository root."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from leafy_ai.datasets import ArchiveDataset
from leafy_ai.vision import embeddings, image_transform, load_backbone, sha256

ROOT = Path(__file__).resolve().parents[1]
NAME = "mobilenet_v3_large"


def check(root):
    frames = {}
    for name, expected in [
        ("plantvillage", dict(train=34704, validation=8602, test=10999)),
        ("plantdoc", dict(train=1855, validation=461, test=226, quarantine=36)),
    ]:
        df = pd.read_csv(root / f"data/processed/{name}.csv", keep_default_na=False)
        if (
            df.split.value_counts().to_dict() != expected
            or df.groupby("group_id").split.nunique().max() != 1
            or df.groupby("sha256").split.nunique().max() != 1
            or not df.image_valid.astype(str).str.lower().eq("true").all()
        ):
            raise ValueError(f"Inspect {name} audit before fitting")
        frames[name] = df
    if set(frames["plantdoc"].query("split=='test'").sha256) & set(
        frames["plantvillage"].query("split!='test'").sha256
    ):
        raise ValueError("PlantDoc test overlap")
    return frames


def preview(data, out, seed):
    rng = random.Random(seed)
    canvas = Image.new("RGB", (4 * 412, 10 * 236), "#f3f6f2")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=14)
    selected = []
    for i, label in enumerate(data.classes):
        x, y = 412 * (i % 4), 236 * (i // 4)
        draw.text((x + 6, y + 7), label, fill="#142f28", font=font)
        choices = rng.sample([j for j, r in enumerate(data.rows) if r["label"] == label], 2)
        for k, j in enumerate(choices):
            canvas.paste(data[j][0].resize((196, 196)), (x + 6 + 202 * k, y + 30))
            selected.append(data.rows[j])
    canvas.save(out / "PlantVillage.jpg", quality=94)
    pd.DataFrame(selected).to_csv(out / "preview.csv", index=False)
    data.close()


@torch.no_grad()
def encode(model, data, batch, workers, device):
    features, targets = [], []
    start = time.time()
    for i, (im, y) in enumerate(DataLoader(data, batch_size=batch, num_workers=workers)):
        features.append(embeddings(model, im.to(device, memory_format=torch.channels_last)).cpu())
        targets.append(y)
        if i % 50 == 0:
            print(
                data.rows[0]["split"], i * batch + len(y), round(time.time() - start, 1), flush=True
            )
    data.close()
    return torch.cat(features), torch.cat(targets)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, default=160)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=ROOT / "runs/mobile")
    args = p.parse_args()
    if args.epochs < 1 or args.size < 32:
        p.error("Invalid epoch count or input size")
    seed = 42
    torch.manual_seed(seed)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    frames = check(ROOT)
    for name, df in frames.items():
        df[df.sha256.duplicated(False) | df.split.eq("quarantine")].to_csv(
            out / f"{name}_audit.csv", index=False
        )
    train, valid = [ArchiveDataset(ROOT, "plantvillage", s) for s in ("train", "validation")]
    if len(train.classes) != 38 or train.classes != valid.classes:
        raise ValueError("Check labels")
    preview(train, out, seed)
    model = load_backbone(NAME, ROOT / "models/weights", len(train.classes)).to(
        args.device, memory_format=torch.channels_last
    )
    model.eval().requires_grad_(False)
    head = model.classifier.requires_grad_(True)
    train.transform = valid.transform = image_transform(training=False, size=args.size)
    x, y = encode(model, train, 64, args.workers, args.device)
    v, t = encode(model, valid, 64, args.workers, args.device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.001)
    history = []
    best = -1
    for epoch in range(1, args.epochs + 1):
        loss_sum = 0.0
        head.train()
        for idx in torch.randperm(len(y)).split(64):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(
                head(x[idx].to(args.device)), y[idx].to(args.device)
            )
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(idx)
        head.eval()
        with torch.no_grad():
            logits = torch.cat([head(z.to(args.device)).cpu() for z in v.split(256)])
        pred = logits.argmax(1)
        report = classification_report(
            t, pred, target_names=train.classes, output_dict=True, zero_division=0
        )
        score = report["macro avg"]["f1-score"]
        history.append(
            dict(
                epoch=epoch,
                loss=loss_sum / len(y),
                validation_macro_f1=score,
                accuracy=report["accuracy"],
            )
        )
        print(history[-1], flush=True)
        if score > best:
            best = score
            torch.save(model.state_dict(), out / "mobile.pt")
            cm = confusion_matrix(t, pred, labels=range(38))
            pd.DataFrame(cm, index=train.classes, columns=train.classes).to_csv(
                out / "confusion.csv"
            )
            pd.DataFrame(report).T.to_csv(out / "metrics.csv")
            meta = dict(
                model=NAME,
                class_to_idx=train.class_to_idx,
                seed=seed,
                epoch=epoch,
                size=args.size,
                transform=str(train.transform),
                optimizer="AdamW 0.001 batch 64",
                torch=str(torch.__version__),
                validation=history[-1],
                checkpoint=sha256(out / "mobile.pt"),
                manifest=sha256(ROOT / "data/processed/plantvillage.csv"),
                imagenet=sha256(ROOT / "models/weights/mobilenet_v3_large-5c1a4163.pth"),
            )
            (out / "model.json").write_text(json.dumps(meta, indent=2))
            mistakes = pd.DataFrame(valid.rows)
            mistakes["prediction"] = [train.classes[i] for i in pred]
            mistakes["confidence"] = logits.softmax(1).amax(1).numpy()
            mistakes[mistakes.prediction != mistakes.label].sort_values(
                "confidence", ascending=False
            ).to_csv(out / "review_candidates.csv", index=False)
            if epoch == 1:
                torch.save(model.state_dict(), out / "smoke.pt")
        pd.DataFrame(history).to_csv(out / "training.csv", index=False)
    import matplotlib.pyplot as plt

    cm = pd.read_csv(out / "confusion.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(14, 13), layout="constrained")
    im = ax.imshow(cm.values / cm.values.sum(1, keepdims=True), vmin=0, vmax=1, cmap="viridis")
    ax.set(
        xticks=np.arange(38),
        yticks=np.arange(38),
        yticklabels=cm.index,
        xticklabels=cm.columns,
        xlabel="Prediction",
        ylabel="Source label",
        title="PlantVillage   /   validation   /   row fractions",
    )
    ax.tick_params(axis="x", rotation=90, labelsize=8)
    fig.colorbar(im, ax=ax, shrink=0.6)
    fig.savefig(out / "Confusion.png", dpi=140)


if __name__ == "__main__":
    main()
