"""Audit exact and thumbnail matches without changing the published split."""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from PIL import Image

TOLERANCE = 0.92
COLUMNS = (
    "left",
    "right",
    "left_split",
    "right_split",
    "cross_split",
    "same_bytes",
    "same_rgb",
    "max_r",
    "transform_on_right",
    "component",
)


def fingerprint(image):
    """Resize first, then compare each of the eight square symmetries."""
    small = image.convert("L").resize((12, 12), Image.Resampling.BILINEAR)
    a = np.asarray(small, dtype=np.float64)
    a -= a.mean()
    n = np.linalg.norm(a)
    if n == 0:
        raise ValueError("Flat thumbnail, inspect separately")
    return a / n


def audit(rows, fingerprints):
    x = np.stack(fingerprints)
    flat = x.reshape(len(x), -1)
    best = np.full((len(x), len(x)), -np.inf)
    winner = np.zeros_like(best, dtype=np.uint8)
    labels = []
    for name, arrays in [("", x), ("flip_lr+", x[:, :, ::-1])]:
        for k in range(4):
            v = np.rot90(arrays, k, axes=(1, 2)).reshape(flat.shape)
            r = flat @ v.T
            winner[r > best] = len(labels)
            best = np.maximum(best, r)
            labels.append(f"{name}rot_ccw_{90 * k}")
    edges = set(zip(*np.where(np.triu(best > TOLERANCE, k=1))))
    for key in ("file_sha256", "rgb_sha256"):
        exact = defaultdict(list)
        for i, row in enumerate(rows):
            exact[row[key]].append(i)
        for indices in exact.values():
            edges.update(combinations(indices, 2))

    parent = list(range(len(x)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in sorted(edges):
        a, b = sorted((root(i), root(j)))
        parent[b] = a
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[root(i)].append(row)
    for i, members in groups.items():
        split_counts = Counter(row["split"] for row in members)
        for row in members:
            row.update(
                component=rows[i]["photo_id"],
                component_size=len(members),
                mixed_component=int(len(split_counts) > 1),
            )
    links = []
    for i, j in sorted(edges):
        a, b = rows[i], rows[j]
        links.append(
            {
                "left": a["photo_id"],
                "right": b["photo_id"],
                "left_split": a["split"],
                "right_split": b["split"],
                "cross_split": int(a["split"] != b["split"]),
                "same_bytes": int(a["file_sha256"] == b["file_sha256"]),
                "same_rgb": int(a["rgb_sha256"] == b["rgb_sha256"]),
                "max_r": f"{min(1.0, best[i, j]):.8f}",
                "transform_on_right": labels[winner[i, j]],
                "component": a["component"],
            }
        )
    links.sort(
        key=lambda row: (
            -row["cross_split"],
            -float(row["max_r"]),
            row["left"],
            row["right"],
        )
    )
    stats = {
        "photos": len(x),
        "pairs_checked": len(x) * (len(x) - 1) // 2,
        "exact_bytes_pairs": sum(r["same_bytes"] for r in links),
        "exact_rgb_pairs": sum(r["same_rgb"] for r in links),
        "candidate_pairs": len(links),
        "cross_split_pairs": sum(r["cross_split"] for r in links),
        "components_including_singles": len(groups),
        "non_singleton_components": sum(len(g) > 1 for g in groups.values()),
        "largest_component": max(map(len, groups.values())),
        "mixed_components": sum(g[0]["mixed_component"] for g in groups.values()),
        "mixed_component_photos": dict(
            Counter(r["split"] for r in rows if r["mixed_component"])
        ),
    }
    for name, subset in [
        ("all", np.triu(np.ones_like(best, dtype=bool), 1)),
        (
            "train_val",
            np.array(
                [
                    [r["split"] == "train" and s["split"] == "val" for s in rows]
                    for r in rows
                ]
            ),
        ),
    ]:
        if subset.any():
            i, j = np.unravel_index(
                np.argmax(np.where(subset, best, -np.inf)), best.shape
            )
            stats["strongest_" + name] = [
                rows[i]["photo_id"],
                rows[j]["photo_id"],
                round(min(1.0, float(best[i, j])), 8),
                labels[winner[i, j]],
            ]
    return links, stats
