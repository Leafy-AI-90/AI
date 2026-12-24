"""Train separate MobileNetV3 heads using author or reviewed image labels."""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from phone_baseline import NAME, ROOT, encode
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix

from leafy_ai.datasets import ArchiveDataset
from leafy_ai.vision import image_transform, load_backbone, sha256


def verify(df, task):
    if df[["sha256", "group_id", "label", "split"]].isna().any().any():
        raise ValueError("Incomplete image identities")
    for c in ("group_id", "sha256"):
        if df.groupby(c).split.nunique().max() > 1:
            raise ValueError("Split overlap")
    if task == "plantdoc" and (
        df.split.value_counts().to_dict()
        != dict(train=1855, validation=461, test=226, quarantine=36)
        or not df.image_valid.all()
    ):
        raise ValueError("Check PlantDoc manifest")
    if set(df[df.split == "train"].label) != set(df[df.split == "validation"].label):
        raise ValueError("Missing class")


class Photos(torch.utils.data.Dataset):
    def __init__(self, frame, split, transform):
        self.rows = frame[frame.split == split].to_dict("records")
        self.classes = sorted(set(frame[frame.split == "train"].label))
        self.class_to_idx = {s: i for i, s in enumerate(self.classes)}
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        file = ROOT / r["photo"]
        if not file.resolve().is_relative_to(ROOT / "data/raw") or sha256(file) != r["sha256"]:
            raise ValueError("Check photo")
        with Image.open(file) as im:
            return self.transform(ImageOps.exif_transpose(im).convert("RGB")), self.class_to_idx[
                r["label"]
            ]

    def close(self):
        pass


def fit(task):
    torch.manual_seed(42)
    manifest = ROOT / f"data/processed/{task}.csv"
    frame = pd.read_csv(manifest, keep_default_na=False)
    verify(frame, task)
    out = ROOT / "runs" / task
    out.mkdir(parents=True, exist_ok=False)
    transform = image_transform(training=False, size=224)
    a, b = [
        ArchiveDataset(ROOT, task, s, transform)
        if task == "plantdoc"
        else Photos(frame, s, transform)
        for s in ("train", "validation")
    ]
    labels = a.classes
    model = load_backbone(NAME, ROOT / "models/weights", len(labels)).to(
        memory_format=torch.channels_last
    )
    model.eval().requires_grad_(False)
    head = model.classifier.requires_grad_(True)
    x, y = encode(model, a, 32, 0, "cpu")
    v, t = encode(model, b, 32, 0, "cpu")
    opt = torch.optim.AdamW(head.parameters(), lr=0.001)
    weights = y.bincount().float().rsqrt()
    history = []
    best = -1
    for epoch in range(1, 13):
        head.train()
        losses = []
        for i in torch.randperm(len(y)).split(32):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(head(x[i]), y[i], weight=weights)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        head.eval()
        with torch.no_grad():
            logits = head(v)
        pred = logits.argmax(1)
        report = classification_report(
            t, pred, target_names=labels, output_dict=True, zero_division=0
        )
        f1 = report["macro avg"]["f1-score"]
        row = dict(
            epoch=epoch,
            mean_batch_loss=float(np.mean(losses)),
            validation_macro_f1=f1,
            accuracy=report["accuracy"],
            correct=int((pred == t).sum()),
            train=len(y),
            validation=len(t),
        )
        history.append(row)
        print(task, row, flush=True)
        if f1 > best:
            best = f1
            torch.save(model.state_dict(), out / "mobile.pt")
            meta = dict(
                task=task,
                model=NAME,
                class_to_idx=a.class_to_idx,
                seed=42,
                size=224,
                transform=str(transform),
                validation=row,
                checkpoint=sha256(out / "mobile.pt"),
                manifest=sha256(manifest),
                torch=str(torch.__version__),
            )
            (out / "model.json").write_text(json.dumps(meta, indent=2))
            pd.DataFrame(confusion_matrix(t, pred), index=labels, columns=labels).to_csv(
                out / "confusion.csv"
            )
            pd.DataFrame(report).T.to_csv(out / "metrics.csv")
            details = pd.DataFrame(b.rows)
            details["prediction"] = [labels[i] for i in pred]
            details["score"] = logits.softmax(1).amax(1).numpy()
            details.to_csv(out / "validation.csv", index=False)
    pd.DataFrame(history).to_csv(out / "training.csv", index=False)
    (out / "manifest.csv").write_bytes(manifest.read_bytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["plantdoc", "greens", "lettuce", "yellow"])
    fit(p.parse_args().task)
