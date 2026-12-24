"""Verify both Mendeley V1 archives, screen related images, export review sheets."""

import hashlib
import io
import random
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/rice"
OUT = ROOT / "runs/rice"
FILES = [
    (
        "fwcj7stb8r",
        "fd8717c4-0d65-4c80-a76c-3b61cb68e80d",
        "b2d5fbef5a8ef6adefa04a83be7ee5150091f412d40162ecdf9fd2b1b5e24aaf",
    ),
    (
        "92jc6w6mcy",
        "fd65f577-8ca7-4787-98ee-2c574e53debc",
        "093b907cb9e4889bba193c054e1e0fe1558c108a3c6a28b7d675b7c71f710fe8",
    ),
]


def fetch():
    import py7zr

    RAW.mkdir(parents=True, exist_ok=True)
    for d, i, digest in FILES:
        dest = RAW / (d + ".bin")
        if not dest.exists():
            url = f"https://data.mendeley.com/public-files/datasets/{d}/files/{i}/file_downloaded"
            with urllib.request.urlopen(
                urllib.request.Request(
                    url,
                    headers={
                        "Referer": f"https://data.mendeley.com/datasets/{d}/1",
                        "User-Agent": "Mozilla/5.0",
                    },
                ),
                timeout=180,
            ) as r:
                dest.write_bytes(r.read())
        if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Hash mismatch {d}")
    with py7zr.SevenZipFile(RAW / "fwcj7stb8r.bin") as z:
        z.extractall(RAW / "photos")


def groups(frame, thumbs):
    # Group transformed copies by normalized low resolution colour correlation.
    a = np.asarray(thumbs, dtype=np.float32)
    a -= a.mean((1, 2), keepdims=True)
    a /= np.maximum(np.linalg.norm(a.reshape(len(a), -1), axis=1), 1e-6)[:, None, None, None]
    n = len(a)
    edges = []
    ref = a.reshape(n, -1).T.copy()
    for variant in (a, a[:, ::-1]):
        for k in range(4):
            b = np.rot90(variant, k, (1, 2)).reshape(n, -1)
            for j in range(0, n, 512):
                u, v = np.where(b[j : j + 512] @ ref > 0.92)
                edges.extend(zip(u + j, v, strict=True))
    for col in ["sha256"]:
        for ids in frame.groupby(col).indices.values():
            edges.extend((ids[0], i) for i in ids)
    u, v = zip(*edges, strict=True)
    return connected_components(
        coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n)), directed=False
    )[1]


def sheet(f, name):
    canvas = Image.new("RGB", (4 * 366, 202 * ((len(f) + 3) // 4)), "#172627")
    draw = ImageDraw.Draw(canvas)
    for i, r in enumerate(f.itertuples()):
        x = i % 4 * 366
        y = i // 4 * 202
        im = Image.open(ROOT / r.photo).convert("RGB")
        m = Image.open(ROOT / r.mask).convert("L")
        mix = Image.composite(Image.blend(im, Image.new("RGB", im.size, "#ff327a"), 0.55), im, m)
        for j, img in enumerate([im, mix]):
            canvas.paste(ImageOps.pad(img, (178, 178)), (x + 2 + j * 180, y + 2))
        draw.text((x + 5, y + 182), f"{i + 1:02}   {r.pair}   {r.fraction:.2%}", fill="white")
    canvas.save(OUT / name, quality=95)


def main():
    fetch()
    OUT.mkdir(parents=True, exist_ok=True)
    masks = RAW / "binary"
    masks.mkdir(exist_ok=True)
    photos = RAW / "photos/Rice Leaf Disease Images"
    rows = []
    thumbs = []
    with zipfile.ZipFile(RAW / "92jc6w6mcy.bin") as z:
        index = [s for s in z.namelist() if s.lower().endswith(".jpg")]
        keys = [s.split("/", 1)[1] for s in index]
        pictures = [
            p.relative_to(photos).as_posix()
            for p in photos.glob("*/*")
            if p.suffix.lower() == ".jpg"
        ]
        if len(keys) != len(set(keys)) or len(keys) != 5932 or sorted(keys) != sorted(pictures):
            raise ValueError(
                f"Check pair identity {len(keys)}, {len(pictures)}, {len(set(keys) ^ set(pictures))}"
            )
        for key in sorted(keys):
            p = photos / key
            with (
                Image.open(p) as img,
                Image.open(io.BytesIO(z.read("mask-vesrion1/" + key))) as mask,
            ):
                rgb = img.convert("RGB")
                thumbs.append(np.asarray(rgb.resize((12, 12))))
                raw = np.array(mask.convert("L"))
                m = raw >= 128
                dest = masks / p.parent.name / (p.stem + ".png")
                dest.parent.mkdir(exist_ok=True)
                Image.fromarray(m.astype("uint8") * 255).save(dest)
                # Record recurring suffixes for review. They are not reliable identities.
                suffix = int(p.stem.split("_")[-1])
                period = {"Blast": 80, "Brownspot": 100, "Bacterialblight": 132, "Tungro": 277}[
                    p.parent.name
                ]
                rows.append(
                    dict(
                        pair=key,
                        photo=p.relative_to(ROOT).as_posix(),
                        mask=dest.relative_to(ROOT).as_posix(),
                        source_label=p.parent.name,
                        width=img.width,
                        height=img.height,
                        mask_width=mask.width,
                        mask_height=mask.height,
                        mode=mask.mode,
                        fraction=m.mean(),
                        midtones=int(((raw > 32) & (raw < 223)).sum()),
                        sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                        family=p.parent.name + str(suffix % period),
                        usable=img.size == mask.size and 0 < m.mean() < 1,
                    )
                )
    f = pd.DataFrame(rows)
    f["group_id"] = groups(f, thumbs)
    f["split"] = "train"
    rng = random.Random(42)
    for _, block in f.groupby("source_label"):
        ids = sorted(block.group_id.unique())
        rng.shuffle(ids)
        f.loc[f.group_id.isin(ids[: max(1, round(0.2 * len(ids)))]), "split"] = "validation"
    f.loc[~f.usable | f.groupby("group_id").source_label.transform("nunique").gt(1), "split"] = (
        "quarantine"
    )
    f["duplicate_file"] = f.sha256.duplicated(False)
    f["mask_area_conflict"] = f.groupby("sha256").fraction.transform("nunique").gt(1)
    f.to_csv(OUT / "pairs.csv", index=False)
    for split in ("train", "validation"):
        sub = f[(f.split == split) & f.source_label.isin(["Blast", "Brownspot"])]
        picks = (
            sub.sort_values(["duplicate_file", "pair"])
            .drop_duplicates("group_id")
            .sort_values("pair")
        )
        picks.to_csv(OUT / (split + "_spot.csv"), index=False)
        for i in range(0, len(picks), 40):
            sheet(picks.iloc[i : i + 40], f"{split}_{i}.jpg")
    print(
        f.groupby(["source_label", "split"]).agg(
            {"pair": "size", "group_id": "nunique", "sha256": "nunique"}
        )
    )
    for split, k in [("train", 10), ("validation", 5)]:
        rows = []
        for _, block in f[f.split == split].groupby("source_label"):
            rows.append(block.sample(frac=1, random_state=42).drop_duplicates("group_id").head(k))
        selected = pd.concat(rows)
        selected.to_csv(OUT / (split + ".csv"), index=False)
        sheet(selected, split + ".jpg")


if __name__ == "__main__":
    main()
