"""Read-only checks of archived audit outputs, optional comparison with training."""

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def require(value, msg):
    if not value:
        raise ValueError(msg)


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify(folder, split):
    checks = read(folder / "checksums.csv")
    photos = read(folder / "photos.csv")
    poly = read(folder / "polygons.csv")
    pairs = read(folder / "plant_pairs.csv")
    graph = read(folder / "plant_groups.csv")
    coarse = read(folder / "similarity.csv")
    points = read(folder / "inliers.csv")
    require(
        len(checks) == 1155 and len(poly) == 909 and len(photos) == 575,
        "Unexpected record count",
    )
    require(
        all(
            (r["published"] != r["sha256"]) == r["path"].startswith("labels/")
            for r in checks
        ),
        "Manifest exception set changed",
    )
    require(
        all(
            len({p[k] for p in photos}) == 575
            for k in ["photo_id", "file_sha256", "rgb_sha256"]
        ),
        "Photo ID, JPEG or RGB duplication",
    )
    require(
        Counter(p["photo_id"] for p in poly)
        == {p["photo_id"]: int(p["instances"]) for p in photos},
        "Polygon count mismatch",
    )
    require(
        sum(int(p["vertices"]) for p in poly) == 52288
        and sum(p["valid"] == "0" for p in poly) == 7,
        "Geometry mismatch",
    )
    require(
        len(coarse) == 20155 and sum(int(c["cross_split"]) for c in coarse) == 6507,
        "Unexpected coarse screen count",
    )
    print(
        "Matched 575 photos, 909 polygons, 52,288 vertices and 1,155 manifest records."
    )
    require(
        len(graph) == 575
        and {p["photo_id"] for p in graph} == {p["photo_id"] for p in photos},
        "Group coverage",
    )
    by_id = {p["photo_id"]: p for p in graph}
    by_group = defaultdict(list)
    for p in graph:
        by_group[p["component"]].append(p)
    for members in by_group.values():
        n = sum(p["split"] == "train" for p in members)
        for p in members:
            require(
                int(p["size"]) == len(members)
                and int(p["train"]) == n
                and int(p["val"]) == len(members) - n
                and bool(int(p["mixed"])) == (0 < n < len(members))
                and bool(int(p["sensitivity_val"])) == (n == 0),
                "Group split mismatch",
            )
    edges = [r for r in pairs if r["flag"] == "1"]
    require(
        len(edges) == 45 and sum(int(c["cross_split"]) for c in edges) == 16,
        "Foreground screen mismatch",
    )
    require(
        Counter((p["left"], p["right"]) for p in points)
        == {(r["left"], r["right"]): int(r["inliers"]) for r in edges},
        "Inlier mismatch",
    )
    for r in edges:
        x, y = r["left"], r["right"]
        require(by_id[x]["component"] == by_id[y]["component"], "Flagged edge split")
        if r["cross_split"] == "1":
            require(
                (folder / "review/alignment" / f"{x}_{y}.jpg").is_file(),
                "Missing pair sheet",
            )
    subset = [p for p in graph if p["sensitivity_val"] == "1"]
    require(
        len(subset) == 100 and len({p["component"] for p in subset}) == 97,
        "Sensitivity mismatch",
    )
    print(
        "Verified 45 foreground links, 16 across splits. Sensitivity uses 100 photos in 97 groups."
    )
    if split:
        records = read(split)
        require(len(records) == len(photos), "Different training photo count")
        for x, y in zip(records, photos, strict=True):
            for a, b in [
                ("photo_id", "photo_id"),
                ("split", "split"),
                ("plant_count", "instances"),
                ("positive_px", "mask_pixels_256"),
                ("mask_sha256", "mask_sha256_256"),
            ]:
                require(x[a] == y[b], (x["photo_id"], a))
        print(
            "Verified all 575 training assignments, instance counts, mask areas and mask SHA-256s."
        )
        print("Training ledger SHA-256", hashlib.sha256(split.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, default=HERE / "evidence")
    parser.add_argument("--training", type=Path)
    opts = parser.parse_args()
    verify(opts.evidence, opts.training)
