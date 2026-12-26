"""Draft dark-spot outlines inside published boxes. Output is unreviewed pseudo-labels."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

TURN = {
    0: lambda b: b,
    90: lambda b: [b[1], 1 - b[0], b[3], b[2]],
    180: lambda b: [1 - b[0], 1 - b[1], b[2], b[3]],
    270: lambda b: [1 - b[1], b[0], b[3], b[2]],
}


def orientation(img, items):
    """Boxes from many source photos ignore camera rotation. Score brown contrast for 4 turns."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    light, red = lab[..., 0], lab[..., 1]
    s = red - cv2.GaussianBlur(red, (0, 0), 18)
    s += 0.35 * np.clip(cv2.GaussianBlur(light, (0, 0), 18) - light, 0, None)
    s = cv2.GaussianBlur(s, (0, 0), 1.5)
    h, w = s.shape
    score = {}
    for angle, f in TURN.items():
        vals = []
        for x, y, bw, bh in map(f, items):
            q = s[
                max(0, int((y - bh / 4) * h)) : int((y + bh / 4) * h) + 1,
                max(0, int((x - bw / 4) * w)) : int((x + bw / 4) * w) + 1,
            ]
            vals.append(q.mean() if q.size else -9)
        score[angle] = float(np.mean(vals))
    order = sorted(score, key=score.get, reverse=True)
    return order[0], score[order[0]] - score[order[1]], score[order[0]]


def thumb(img):
    a = cv2.resize(img, (12, 12), interpolation=cv2.INTER_AREA).astype(float).ravel()
    a -= a.mean()
    return a / np.linalg.norm(a)


def boxes(path):
    out = []
    for line in path.read_text().splitlines():
        v = line.split()
        if len(v) >= 5:
            out.append([float(t) for t in v[1:5]])
    return out


def choose(paths, count, limit=0.92):
    """Farthest point sampling on thumbnails, so near copies are never both selected."""
    feats = np.stack([thumb(cv2.imread(str(p))) for p in paths])
    corr = feats @ feats.T
    picked = [int(np.argmin(corr.mean(1)))]
    best = corr[picked[0]].copy()
    while len(picked) < count:
        i = int(np.argmin(best))
        if best[i] > limit:
            break
        picked.append(i)
        best = np.maximum(best, corr[i])
    return picked


def spot(img, box, scale=6, strict=False):
    """Segment dark or tan centre in one box by contrast against ring of surrounding leaf."""
    h, w = img.shape[:2]
    cx, cy, bw, bh = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    pad = max(5, 0.35 * max(bw, bh))
    x0, y0 = int(max(0, cx - bw / 2 - pad)), int(max(0, cy - bh / 2 - pad))
    x1, y1 = int(min(w, cx + bw / 2 + pad)), int(min(h, cy + bh / 2 + pad))
    patch = img[y0:y1, x0:x1]
    if min(patch.shape[:2]) < 6:
        return np.zeros((h, w), np.uint8), 0.0
    big = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(big, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab = cv2.GaussianBlur(lab, (0, 0), scale * 0.4)
    H, W = big.shape[:2]
    yy, xx = np.mgrid[:H, :W]
    u = (xx / scale + x0 - cx) / max(bw / 2, 1)
    v = (yy / scale + y0 - cy) / max(bh / 2, 1)
    inside = (np.abs(u) <= 1.05) & (np.abs(v) <= 1.05)
    ring = ~inside
    # Redness (a) separates brown from green and from yellow halo; darkness helps on dark centres.
    a = lab[..., 1]
    ref_a, ref_l = np.median(a[ring]), np.median(lab[..., 0][ring])
    score = (a - ref_a) + 0.35 * np.clip(ref_l - lab[..., 0], 0, None)
    vals = score[inside]
    s8 = np.clip((vals - vals.min()) / max(np.ptp(vals), 1e-3) * 255, 0, 255).astype(np.uint8)
    cut, _ = cv2.threshold(s8.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    level = vals.min() + cut / 255 * np.ptp(vals)
    if strict:
        # Second split among bright pixels near box centre drops halo and leaf veins.
        near = np.hypot(u, v) < 0.8
        level = max(level, 0.5 * (level + np.percentile(score[near], 98)))
    mask = ((score > level) & inside).astype(np.uint8)
    size = scale * 2 - 1 if strict else scale
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    n, lbl, st, cen = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return np.zeros((h, w), np.uint8), 0.0
    r = np.hypot((cen[1:, 0] / scale + x0 - cx) / bw, (cen[1:, 1] / scale + y0 - cy) / bh)
    keep = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA] * np.exp(-4 * r**2)))
    m = (lbl == keep).astype(np.uint8)
    cont, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    m = cv2.drawContours(np.zeros_like(m), cont, -1, 1, -1)
    contrast = float(score[m > 0].mean() - np.median(score[ring]))
    full = np.zeros((h, w), np.uint8)
    small = cv2.resize(m * 255, (patch.shape[1], patch.shape[0]), interpolation=cv2.INTER_AREA)
    full[y0:y1, x0:x1] = (small > 127).astype(np.uint8)
    return full, contrast


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=100)
    args = p.parse_args()
    d = pd.concat(
        [pd.read_csv(f).assign(base=str(f.parent)) for f in sorted(args.root.glob("*/*.csv"))],
        ignore_index=True,
    )
    d = d[d.flag.isna() & (d.boxes > 0)].reset_index(drop=True)
    turns = [
        orientation(cv2.imread(str(Path(r.base) / r.file)), boxes(Path(r.base) / r.box_file))
        for r in d.itertuples()
    ]
    d["turn"], d["turn_margin"], d["turn_score"] = zip(*turns, strict=True)
    args.out.mkdir(parents=True, exist_ok=True)
    d[["id", "file", "boxes", "turn", "turn_margin", "turn_score"]].round(2).to_csv(
        args.out / "orientation.csv", index=False
    )
    clear = (d.turn_margin >= 5) & (d.turn_score >= 6)
    print("turns", d.turn.value_counts().to_dict(), "clear", d[clear].turn.value_counts().to_dict())
    d = d[clear].reset_index(drop=True)
    d = d.iloc[choose([Path(r.base) / r.file for r in d.itertuples()], args.count)]
    (args.out / "photos").mkdir(parents=True, exist_ok=True)
    (args.out / "masks").mkdir(exist_ok=True)
    rows, photos = [], []
    for r in d.sort_values("id").itertuples():
        img = cv2.imread(str(Path(r.base) / r.file))
        total = np.zeros(img.shape[:2], np.uint8)
        for j, b in enumerate(boxes(Path(r.base) / r.box_file), 1):
            b = TURN[r.turn](b)
            m, contrast = spot(img, b)
            total |= m
            area = b[2] * b[3] * img.shape[0] * img.shape[1]
            fill = float(m.sum() / max(area, 1))
            flag = "weak" if contrast < 8 or fill < 0.12 or fill > 0.85 or m.sum() < 12 else ""
            cont, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            poly = max(cont, key=cv2.contourArea)[:, 0].ravel().tolist() if cont else []
            rows.append(
                dict(
                    id=r.id,
                    box_line=j,
                    contrast=round(contrast, 1),
                    fill=round(fill, 2),
                    pixels=int(m.sum()),
                    box=json.dumps([round(t, 5) for t in b]),
                    auto_flag=flag,
                    polygon=json.dumps(poly),
                )
            )
        cv2.imwrite(str(args.out / "photos" / f"{r.id}.png"), img)
        cv2.imwrite(str(args.out / "masks" / f"{r.id}.png"), total * 255)
        photos.append(
            dict(id=r.id, file=r.file, compact_sha256=r.compact_sha256, boxes=r.boxes, turn=r.turn)
        )
    pd.DataFrame(photos).to_csv(args.out / "photos.csv", index=False)
    q = pd.DataFrame(rows)
    q.to_csv(args.out / "spots.csv", index=False)
    print(len(photos), "photos", len(q), "boxes", q.auto_flag.value_counts().to_dict())
