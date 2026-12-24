"""Verify shared Pyramid run and replay both validation sets on CPU."""

import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(root: Path) -> None:
    """Check every indexed file before opening model weights."""
    index = root / "SHA256SUMS.txt"
    if not index.is_file():
        raise FileNotFoundError("Run from extracted Rice_handoff.zip with SHA256SUMS.txt")
    for row in index.read_text(encoding="utf8").splitlines():
        digest, name = row.split("  ", 1)
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Unexpected file path")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {name}")


def main() -> None:
    """Score saved weights without training, network access or test inference."""
    verify(ROOT)
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    sys.path.insert(0, str(ROOT / "src"))
    import pandas as pd
    import torch
    from rice_compare import infer, resize, restore
    from rice_external import validation
    from rice_transfer import SIZE, inputs, read_records, reference, refine, stats

    torch.set_num_threads(2)
    folder = ROOT / "runs/rice_pyramid"
    enc, net, threshold = restore(folder)
    data = refine(read_records())
    if data.split.value_counts().to_dict() != {"train": 180, "validation": 25}:
        raise ValueError("Training selection changed")
    saved = pd.read_csv(folder / "manifest.csv")
    if not saved[["pair", "split", "sha256"]].equals(data[["pair", "split", "sha256"]]):
        raise ValueError("Manifest mismatch")
    for name, rows, expected in (
        ("Primary", data[data.split == "validation"], (8459, 2308, 2877)),
        ("External", validation(ROOT / "external"), (6797, 1051, 9657)),
    ):
        x, _ = inputs(rows)
        q = resize(infer(enc, net, x), SIZE)
        result = stats(q, reference(rows), threshold)
        print(f"{name} n={len(rows)} IoU={result['IoU']:.2%} recall={result['recall']:.2%}")
        if tuple(result[k] for k in ("tp", "fp", "fn")) != expected:
            raise ValueError("Pixel counts changed. Check software versions and CPU rounding.")


if __name__ == "__main__":
    main()
