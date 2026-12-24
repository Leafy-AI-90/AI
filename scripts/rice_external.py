"""Audit external lesion pairs and score fixed source validation splits only."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from rice_compare import infer, resize, restore
from rice_transfer import SIZE, inputs, reference, stats

from leafy_ai.vision import sha256

SPLITS = {"RB": {"train", "valid", "test"}, "PS": {"train", "validation", "test"}}


def local(root: Path, name: str) -> Path:
    """Resolve file references inside supplied dataset root."""
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Path outside dataset")
    return path


def validation(root: Path) -> pd.DataFrame:
    """Check source hashes and binary conversion before scoring validation rows."""
    rows = pd.read_csv(root / "masks.csv")
    if rows.id.duplicated().any() or rows.empty:
        raise ValueError("Expected unique identifiers")
    selected = []
    for r in rows.itertuples():
        if r.split not in SPLITS.get(r.source, set()):
            raise ValueError("Unexpected source split")
        if r.split not in {"valid", "validation"}:
            continue
        photo, raw, mask = [local(root, p) for p in [r.image, r.raw_mask, r.binary_mask]]
        if sha256(photo) != r.image_sha256 or sha256(raw) != r.mask_sha256:
            raise ValueError(f"Source checksum mismatch for {r.id}")
        with Image.open(photo) as im, Image.open(raw) as source, Image.open(mask) as binary:
            if im.size != source.size or im.size != binary.size:
                raise ValueError(f"Dimension mismatch for {r.id}")
            pixels = np.asarray(source)
            if pixels.ndim == 3:
                pixels = pixels[:, :, :3].max(2)
            if not np.array_equal(np.asarray(binary), (pixels > 0).astype("uint8") * 255):
                raise ValueError(f"Binary mask mismatch for {r.id}")
        selected.append(
            dict(id=r.id, source=r.source, photo=photo, mask=mask, sha256=r.image_sha256)
        )
    if not selected:
        raise ValueError("No validation pairs")
    return pd.DataFrame(selected)


def run(root: Path, model: Path, out: Path) -> None:
    """Report per image and pooled pixel counts with frozen checkpoint settings."""
    d = validation(root)
    enc, net, threshold = restore(model)
    x, _ = inputs(d)
    q = resize(infer(enc, net, x, views=1), SIZE)
    gt = reference(d)
    report = [
        dict(id=r.id, source=r.source, **stats(q[i], gt[i], threshold))
        for i, r in enumerate(d.itertuples())
    ]
    for name, part in d.groupby("source"):
        idx = part.index.tolist()
        report.append(dict(id="pooled", source=name, **stats(q[idx], gt[idx], threshold)))
    report.append(dict(id="pooled", source="all", **stats(q, gt, threshold)))
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report).to_csv(out, index=False, mode="x")
    print(pd.DataFrame(report).tail(d.source.nunique() + 1).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.model, args.out)
