"""Prepare public photo manifests with explicit visual review and checksum guards."""

import argparse
import hashlib
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LETTUCE = "https://api.kaggle.com/v1/datasets/download/baronn/lettuce-npk-dataset"


def prepare(task):
    df = pd.read_csv(ROOT / f"data/{task}_review.csv")
    df = df[df.review == "foliage"].copy()
    raw = ROOT / "data/raw"
    (raw / "observed").mkdir(exist_ok=True, parents=True)
    (raw / "lettuce").mkdir(exist_ok=True)
    source = None
    if task == "lettuce":
        archive = raw / "lettuce.zip"
        if not archive.exists():
            urllib.request.urlretrieve(LETTUCE, archive)
        source = zipfile.ZipFile(archive)
        df["photo"] = "data/raw/lettuce/" + df.id.astype(str) + ".png"
    try:
        for r in df.itertuples():
            path = (ROOT / r.photo).resolve()
            if not path.is_relative_to(raw):
                raise ValueError("Invalid photo path")
            if path.exists():
                data = path.read_bytes()
            elif source:
                data = source.read(r.member)
            else:
                with urllib.request.urlopen(r.url, timeout=30) as request:
                    data = request.read()
            if hashlib.sha256(data).hexdigest() != r.sha256:
                raise ValueError("Photo changed: " + r.photo)
            if not path.exists():
                path.write_bytes(data)
    finally:
        if source:
            source.close()
    (ROOT / "data/processed").mkdir(exist_ok=True)
    df.to_csv(ROOT / f"data/processed/{task}.csv", index=False)
    if task == "lettuce":
        subset = df[df.visible_yellow.isin(["yellow_visible", "no_clear_yellow"])].copy()
        subset["label"] = subset.visible_yellow
        subset.to_csv(ROOT / "data/processed/yellow.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["lettuce", "greens"])
    prepare(p.parse_args().task)
